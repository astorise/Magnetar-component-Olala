//! Experimental f32 graph for an explicit geodesic Mamba-3/TPA profile.
//! Checkpoint ingestion and whole-model numerical qualification remain open.

wit_bindgen::generate!({
    path: "wit/model-component-graph.wit",
    world: "model-component-graph-producer",
});

use magnetar::model_component_graph::graph_builder::{
    Attribute, AttributeValue, GraphPhase, KvCacheRole, TensorShape, add_node, add_node_outputs,
    begin_graph, declare_input, finish_graph, kv_resource, recurrent_input, recurrent_output,
    recurrent_resource, weight_edge, windowed_kv_history_input, windowed_kv_history_output,
};
use magnetar::model_component_graph::model_config::{
    self, ArchitectureConfig, ExpertNormalizationMode, ExpertRoutingConfig, ExpertScoring,
    GateActivation, GeodesicHybridConfig, GeodesicHybridMixer, MoeConfig,
};

fn shape(dimensions: Vec<u64>) -> TensorShape {
    TensorShape { dimensions }
}

fn attr(name: &str, value: AttributeValue) -> Attribute {
    Attribute {
        name: name.into(),
        value,
    }
}

fn integer(name: &str, value: u64) -> Attribute {
    attr(
        name,
        AttributeValue::Integer(i64::try_from(value).expect("dimension fits i64")),
    )
}

fn float(name: &str, value: f64) -> Attribute {
    attr(name, AttributeValue::FloatValue(value))
}

fn boolean(name: &str, value: bool) -> Attribute {
    attr(name, AttributeValue::Boolean(value))
}

fn text(name: &str, value: &str) -> Attribute {
    attr(name, AttributeValue::Text(value.into()))
}

fn multiply(a: u64, b: u64) -> u64 {
    a.checked_mul(b).expect("dimension product overflow")
}

fn finite_f32(value: f64) -> bool {
    value.is_finite() && (value as f32).is_finite()
}

fn positive_f32(value: f64) -> bool {
    finite_f32(value) && (value as f32) > 0.0
}

fn weight(layer: u64, name: &str) -> String {
    weight_edge(&format!("layers.{layer}.{name}"))
}

fn node(
    id: &str,
    operator: &str,
    family: &str,
    attrs: &[Attribute],
    inputs: &[String],
    dims: Vec<u64>,
) -> String {
    add_node(id, operator, family, attrs, inputs, &shape(dims), None)
}

/// Require the declared configuration instead of substituting a similar form.
fn profile(config: &ArchitectureConfig) -> (GeodesicHybridConfig, MoeConfig, ExpertRoutingConfig) {
    let hybrid = model_config::geodesic_hybrid().expect("geodesic hybrid configuration required");
    assert_eq!(hybrid.layers.len(), config.num_hidden_layers as usize);
    assert!(config.num_hidden_layers > 0 && config.hidden_size > 0 && config.vocabulary_size > 0);
    assert!(!config.attention_bias && !config.tie_word_embeddings);
    assert!(config.rope_scaling_factor.is_none() && model_config::rope_scaling().is_none());
    let positions = model_config::rope_layers().expect("explicit non-RoPE selection required");
    assert_eq!(positions.len(), hybrid.layers.len());
    assert!(positions.iter().all(|enabled| !enabled));
    assert_eq!(
        model_config::hidden_activation().as_deref(),
        Some("relu_squared")
    );

    let moe = model_config::mixture_of_experts().expect("mixture of experts required");
    if let Some(layers) = model_config::mixture_of_experts_layers() {
        assert_eq!(layers.len(), hybrid.layers.len());
        assert!(layers.iter().all(|enabled| *enabled));
    }
    let routing = model_config::expert_routing().expect("expert routing required");
    assert!(matches!(routing.scoring, ExpertScoring::Sigmoid));
    assert!(routing.groups.is_none() && routing.selection_bias && !routing.shared_expert_gated);
    assert!(positive_f32(routing.routed_scaling_factor));
    assert!(matches!(
        model_config::expert_normalization(),
        Some(ExpertNormalizationMode::MultipleExperts)
    ));
    assert!(moe.normalize_top_k && moe.experts > 1 && moe.experts_per_token > 0);
    assert!(moe.experts_per_token <= moe.experts && moe.expert_intermediate_size > 0);
    assert!(
        moe.shared_expert_intermediate_size
            .is_some_and(|size| size > 0)
    );

    let mamba = &hybrid.mamba3;
    assert!(mamba.heads > 0 && mamba.head_dimension > 0 && mamba.groups == 1 && mamba.rank > 0);
    assert_eq!(
        multiply(u64::from(mamba.heads), mamba.head_dimension),
        multiply(2, config.hidden_size)
    );
    assert!(mamba.state_dimension >= 4 && mamba.state_dimension.is_multiple_of(2));
    assert_eq!(mamba.angles, mamba.state_dimension / 4);
    assert!(positive_f32(mamba.epsilon) && positive_f32(mamba.decay_floor));
    let attention = &hybrid.attention;
    assert!(attention.query_heads > 0 && attention.signal_heads > 0 && attention.kv_heads > 0);
    assert_eq!(
        attention.query_heads,
        attention
            .signal_heads
            .checked_add(attention.kv_heads)
            .expect("head count overflow")
    );
    assert_eq!(attention.signal_heads % attention.kv_heads, 0);
    assert!(attention.head_dimension > 0 && attention.rank > 0 && attention.window_left > 0);
    assert_eq!(attention.query_heads, config.num_attention_heads);
    assert_eq!(attention.kv_heads, config.num_key_value_heads);
    assert_eq!(attention.head_dimension, config.head_dimension);
    assert!(positive_f32(attention.epsilon) && positive_f32(attention.score_scale));
    assert!(finite_f32(attention.softcap) && attention.softcap >= 0.0);
    assert!(attention.softcap == 0.0 || (attention.softcap as f32) > 0.0);
    assert!(i64::try_from(attention.window_left).is_ok());
    assert!(
        hybrid
            .attention_gate
            .as_ref()
            .is_none_or(|gate| finite_f32(gate.offset))
    );
    assert!(hybrid.routed_input_size > 0 && positive_f32(hybrid.embedding_l2_epsilon));
    assert!(hybrid.max_positions > 0 && hybrid.max_positions <= (1 << 24));
    (hybrid, moe, routing)
}

fn mamba(
    hybrid: &GeodesicHybridConfig,
    layer: u64,
    input: String,
    tokens: u64,
    wrap: bool,
) -> String {
    let m = &hybrid.mamba3;
    let heads = u64::from(m.heads);
    let rank = u64::from(m.rank);
    let state_shapes = [
        shape(vec![heads, m.angles]),
        shape(vec![heads, m.head_dimension, m.state_dimension]),
        shape(vec![rank, heads, m.state_dimension]),
        shape(vec![heads, m.head_dimension]),
    ];
    let resources: Vec<_> = ["angle", "ssm", "key", "input"]
        .into_iter()
        .zip(&state_shapes)
        .map(|(name, shape)| recurrent_resource(layer, name, shape))
        .collect();
    let mut inputs = vec![input];
    inputs.extend(resources.iter().map(|resource| recurrent_input(resource)));
    for name in [
        "in_proj",
        "in_proj_dyn",
        "dt_bias",
        "b_norm",
        "c_norm",
        "q_bias",
        "k_bias",
        "x_proj",
        "z_proj",
        "out_proj",
        "skip",
    ] {
        inputs.push(weight(layer, &format!("mamba3.{name}")));
    }
    let attrs = [
        integer("heads", heads),
        integer("groups", u64::from(m.groups)),
        integer("rank", rank),
        integer("head_dim", m.head_dimension),
        integer("state_dim", m.state_dimension),
        integer("angles", m.angles),
        float("epsilon", m.epsilon),
        float("decay_floor", m.decay_floor),
        boolean("zero_centered_norm", m.zero_centered_norm),
    ];
    let mut outputs = vec![shape(vec![tokens, multiply(heads, m.head_dimension)])];
    outputs.extend(state_shapes.iter().cloned());
    let result = add_node_outputs(
        &format!("layer{layer}.mamba3"),
        "mamba3-mixer",
        "LinearAlgebra",
        &attrs,
        &inputs,
        &outputs,
    );
    let angle = if wrap {
        node(
            &format!("layer{layer}.angle_wrap"),
            "remainder-scalar",
            "Tensor",
            &[float("divisor", std::f64::consts::TAU)],
            &[result[1].clone()],
            vec![heads, m.angles],
        )
    } else {
        result[1].clone()
    };
    recurrent_output(&resources[0], &angle);
    for index in 1..4 {
        recurrent_output(&resources[index], &result[index + 1]);
    }
    result[0].clone()
}

fn attention(
    hybrid: &GeodesicHybridConfig,
    layer: u64,
    input: String,
    tokens: u64,
    position: u64,
) -> String {
    let a = &hybrid.attention;
    let kv = u64::from(a.kv_heads);
    let raw_shape = shape(vec![kv, a.head_dimension]);
    let raw_k = recurrent_resource(layer, "raw-key", &raw_shape);
    let raw_v = recurrent_resource(layer, "raw-value", &raw_shape);
    let key = kv_resource(layer, KvCacheRole::K);
    let value = kv_resource(layer, KvCacheRole::V);
    let previous = position.min(a.window_left);
    let retained = position
        .checked_add(tokens)
        .expect("position overflow")
        .min(a.window_left);
    let history_in = shape(vec![previous.max(1), kv, a.head_dimension]);
    let history_out = shape(vec![retained.max(1), kv, a.head_dimension]);
    let positions = node(
        &format!("layer{layer}.positions"),
        "position-range",
        "Tensor",
        &[integer("position_offset", position)],
        std::slice::from_ref(&input),
        vec![tokens],
    );
    let mut inputs = vec![
        input,
        recurrent_input(&raw_k),
        recurrent_input(&raw_v),
        windowed_kv_history_input(&key, &history_in, a.window_left),
        windowed_kv_history_input(&value, &history_in, a.window_left),
        positions,
    ];
    for name in [
        "query",
        "a_key",
        "b_key",
        "a_value",
        "b_value",
        "shift_key",
        "shift_value",
        "lambda",
        "q_norm",
        "k_norm",
        "softmax_scaler",
    ] {
        inputs.push(weight(layer, &format!("attention.{name}")));
    }
    let attrs = [
        integer("query_heads", u64::from(a.query_heads)),
        integer("kv_heads", kv),
        integer("head_dim", a.head_dimension),
        integer("rank", u64::from(a.rank)),
        integer("past_length", previous),
        float("epsilon", a.epsilon),
        boolean("zero_centered_norm", a.zero_centered_norm),
        float("scale", a.score_scale),
        float("softcap", a.softcap),
        integer("window_left", a.window_left),
        boolean("round_bfloat16", a.round_bfloat16),
    ];
    let outputs = [
        shape(vec![tokens, u64::from(a.signal_heads), a.head_dimension]),
        raw_shape.clone(),
        raw_shape,
        history_out.clone(),
        history_out,
    ];
    let result = add_node_outputs(
        &format!("layer{layer}.attention"),
        "windowed-projected-differential-attention",
        "Attention",
        &attrs,
        &inputs,
        &outputs,
    );
    recurrent_output(&raw_k, &result[1]);
    recurrent_output(&raw_v, &result[2]);
    windowed_kv_history_output(&key, &result[3]);
    windowed_kv_history_output(&value, &result[4]);
    node(
        &format!("layer{layer}.flatten_attention"),
        "flatten-heads",
        "Tensor",
        &[],
        &[result[0].clone()],
        vec![
            tokens,
            multiply(u64::from(a.signal_heads), a.head_dimension),
        ],
    )
}

fn geodesic(
    layer: u64,
    name: &str,
    residual: String,
    branch: String,
    tokens: u64,
    hidden: u64,
) -> String {
    node(
        &format!("layer{layer}.geodesic_{name}"),
        "geodesic-residual",
        "Tensor",
        &[integer("layer_index", layer)],
        &[
            residual,
            branch,
            weight(layer, &format!("geodesic_{name}.scale")),
            weight(layer, &format!("geodesic_{name}.bias")),
        ],
        vec![tokens, hidden],
    )
}

fn experts(
    config: &ArchitectureConfig,
    hybrid: &GeodesicHybridConfig,
    moe: &MoeConfig,
    routing: &ExpertRoutingConfig,
    layer: u64,
    input: String,
    tokens: u64,
) -> String {
    let hidden = config.hidden_size;
    let width = hybrid.routed_input_size;
    let shared_width = moe
        .shared_expert_intermediate_size
        .expect("shared expert required");
    let logits = node(
        &format!("layer{layer}.router"),
        "matmul",
        "LinearAlgebra",
        &[],
        &[input.clone(), weight(layer, "moe.router")],
        vec![tokens, u64::from(moe.experts)],
    );
    let down = node(
        &format!("layer{layer}.routed_down"),
        "matmul",
        "LinearAlgebra",
        &[],
        &[input.clone(), weight(layer, "moe.routed_down")],
        vec![tokens, width],
    );
    let routed = node(
        &format!("layer{layer}.experts"),
        "moe-experts",
        "LinearAlgebra",
        &[
            integer("experts", u64::from(moe.experts)),
            integer("top_k", u64::from(moe.experts_per_token)),
            text("activation", "relu_squared"),
            text("routing_scoring", "sigmoid"),
            text("routing_normalization", "multiple"),
            float("routing_scale", routing.routed_scaling_factor),
        ],
        &[
            down,
            logits,
            weight(layer, "moe.experts_in"),
            weight(layer, "moe.experts_out"),
            weight(layer, "moe.selection_bias"),
        ],
        vec![tokens, width],
    );
    let routed = node(
        &format!("layer{layer}.routed_up"),
        "matmul",
        "LinearAlgebra",
        &[],
        &[routed, weight(layer, "moe.routed_up")],
        vec![tokens, hidden],
    );
    let shared = node(
        &format!("layer{layer}.shared_in"),
        "matmul",
        "LinearAlgebra",
        &[],
        &[input, weight(layer, "moe.shared.in")],
        vec![tokens, shared_width],
    );
    let shared = node(
        &format!("layer{layer}.shared_activation"),
        "activation",
        "Activation",
        &[text("kind", "relu_squared")],
        &[shared],
        vec![tokens, shared_width],
    );
    let shared = node(
        &format!("layer{layer}.shared_out"),
        "matmul",
        "LinearAlgebra",
        &[],
        &[shared, weight(layer, "moe.shared.out")],
        vec![tokens, hidden],
    );
    node(
        &format!("layer{layer}.moe"),
        "add",
        "Tensor",
        &[],
        &[routed, shared],
        vec![tokens, hidden],
    )
}

fn graph(phase: GraphPhase, tokens: u64, position: u64, start: u32, end: u32) -> String {
    let config = model_config::model_config();
    let (hybrid, moe, routing) = profile(&config);
    assert!(tokens > 0 && start <= end && end <= config.num_hidden_layers);
    assert!(
        position
            .checked_add(tokens)
            .is_some_and(|end| end <= hybrid.max_positions)
    );
    // Upstream wraps the first full prefill's angle, while cached steps keep
    // the accumulated angle. A later multi-token pass continues those steps.
    let wrap = matches!(phase, GraphPhase::Prefill) && position == 0;
    begin_graph(phase, tokens, position);
    let mut hidden = if start == 0 {
        let ids = declare_input("token_ids", &shape(vec![tokens]));
        let embedded = node(
            "embedding",
            "embedding",
            "Tensor",
            &[],
            &[ids, weight_edge("token_embedding")],
            vec![tokens, config.hidden_size],
        );
        node(
            "embedding_l2",
            "l2-normalize",
            "Normalization",
            &[float("epsilon", hybrid.embedding_l2_epsilon)],
            &[embedded],
            vec![tokens, config.hidden_size],
        )
    } else {
        declare_input("hidden_states_in", &shape(vec![tokens, config.hidden_size]))
    };
    for layer in u64::from(start)..u64::from(end) {
        let residual = hidden.clone();
        let mixed = match hybrid.layers[layer as usize] {
            GeodesicHybridMixer::Mamba3 => mamba(&hybrid, layer, hidden, tokens, wrap),
            GeodesicHybridMixer::DifferentialTpa => {
                let width = multiply(
                    u64::from(hybrid.attention.signal_heads),
                    hybrid.attention.head_dimension,
                );
                let mut mixed = attention(&hybrid, layer, hidden.clone(), tokens, position);
                if let Some(gate) = &hybrid.attention_gate {
                    let projected = node(
                        &format!("layer{layer}.gate_proj"),
                        "matmul",
                        "LinearAlgebra",
                        &[],
                        &[hidden, weight(layer, "attention.gate_proj")],
                        vec![tokens, width],
                    );
                    let shifted = node(
                        &format!("layer{layer}.gate_offset"),
                        "add-scalar",
                        "Tensor",
                        &[float("value", gate.offset)],
                        &[projected],
                        vec![tokens, width],
                    );
                    let kind = match gate.activation {
                        GateActivation::Silu => "silu",
                        GateActivation::Sigmoid => "sigmoid",
                    };
                    let activated = node(
                        &format!("layer{layer}.gate_activation"),
                        "activation",
                        "Activation",
                        &[text("kind", kind)],
                        &[shifted],
                        vec![tokens, width],
                    );
                    mixed = node(
                        &format!("layer{layer}.gate"),
                        "mul",
                        "Tensor",
                        &[],
                        &[mixed, activated],
                        vec![tokens, width],
                    );
                }
                mixed
            }
        };
        let projected = node(
            &format!("layer{layer}.mixer_proj"),
            "matmul",
            "LinearAlgebra",
            &[],
            &[mixed, weight(layer, "mixer_proj")],
            vec![tokens, config.hidden_size],
        );
        hidden = geodesic(
            layer,
            "mixer",
            residual,
            projected,
            tokens,
            config.hidden_size,
        );
        let residual = hidden.clone();
        let mlp = experts(&config, &hybrid, &moe, &routing, layer, hidden, tokens);
        hidden = geodesic(layer, "mlp", residual, mlp, tokens, config.hidden_size);
    }
    if end == config.num_hidden_layers {
        let logits = node(
            "lm_head",
            "matmul",
            "LinearAlgebra",
            &[],
            &[hidden, weight_edge("lm_head")],
            vec![tokens, config.vocabulary_size],
        );
        finish_graph(&logits)
    } else {
        finish_graph(&hidden)
    }
}

struct Component;
impl Guest for Component {
    fn build_prefill_graph(sequence_length: u64) -> String {
        graph(
            GraphPhase::Prefill,
            sequence_length,
            0,
            0,
            model_config::model_config().num_hidden_layers,
        )
    }
    fn build_decode_graph(cached_token_count: u64) -> String {
        graph(
            GraphPhase::Decode,
            1,
            cached_token_count,
            0,
            model_config::model_config().num_hidden_layers,
        )
    }
    fn build_prefill_graph_segment(
        sequence_length: u64,
        start_layer: u32,
        end_layer: u32,
    ) -> String {
        graph(
            GraphPhase::Prefill,
            sequence_length,
            0,
            start_layer,
            end_layer,
        )
    }
    fn build_decode_graph_segment(
        cached_token_count: u64,
        start_layer: u32,
        end_layer: u32,
    ) -> String {
        graph(
            GraphPhase::Decode,
            1,
            cached_token_count,
            start_layer,
            end_layer,
        )
    }
    fn build_prefill_graph_with_history(sequence_length: u64, cached_token_count: u64) -> String {
        graph(
            GraphPhase::Prefill,
            sequence_length,
            cached_token_count,
            0,
            model_config::model_config().num_hidden_layers,
        )
    }
    fn build_prefill_graph_segment_with_history(
        sequence_length: u64,
        cached_token_count: u64,
        start_layer: u32,
        end_layer: u32,
    ) -> String {
        graph(
            GraphPhase::Prefill,
            sequence_length,
            cached_token_count,
            start_layer,
            end_layer,
        )
    }
}
export!(Component);
