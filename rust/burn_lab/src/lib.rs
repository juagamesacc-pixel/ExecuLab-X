use std::panic;
use std::time::Instant;

use burn::module::{Module, Param};
use burn::nn::conv::{Conv1d, Conv1dConfig};
use burn::nn::loss::{CrossEntropyLossConfig, MseLoss, Reduction};
use burn::nn::{LayerNorm, LayerNormConfig, Linear, LinearConfig, PaddingConfig1d};
use burn::optim::{AdamConfig, GradientsParams, Optimizer, SgdConfig};
use burn::prelude::*;
use burn::tensor::activation::{gelu, relu, sigmoid, tanh};
use burn::tensor::TensorData;
use burn_cubecl::cubecl as _burn_cubecl;
use burn_store::{BurnpackStore, ModuleSnapshot, SafetensorsStore};
use jni::objects::{JClass, JFloatArray, JIntArray, JString};
use jni::sys::jstring;
use jni::JNIEnv;
use onnx_ir::OnnxGraphBuilder;
use serde::{Deserialize, Serialize};
use tokenizers::Tokenizer;

include!(concat!(env!("OUT_DIR"), "/onnx_registry.rs"));

#[derive(Debug, Clone, Serialize, Deserialize)]
struct LayerSpec {
    #[serde(default = "default_layer_type")]
    layer_type: String, // linear | conv1d | layernorm | residual
    in_features: usize,
    out_features: usize,
    #[serde(default = "default_activation")]
    activation: String, // relu | gelu | tanh | sigmoid | linear
    #[serde(default = "default_kernel_size")]
    kernel_size: usize,
    #[serde(default)]
    use_norm: bool,
    #[serde(default)]
    use_residual: bool,
}

fn default_layer_type() -> String {
    "linear".to_string()
}
fn default_activation() -> String {
    "relu".to_string()
}
fn default_kernel_size() -> usize {
    3
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct SerializedLayerWeights {
    #[serde(default = "default_layer_type")]
    layer_type: String,
    in_features: usize,
    out_features: usize,
    #[serde(default = "default_activation")]
    activation: String,
    #[serde(default = "default_kernel_size")]
    kernel_size: usize,
    #[serde(default)]
    use_norm: bool,
    #[serde(default)]
    use_residual: bool,
    weights: Vec<f32>,
    biases: Vec<f32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ModelCheckpointPayload {
    #[serde(default)]
    architecture_type: String,
    input_dim: usize,
    output_dim: usize,
    #[serde(default)]
    loss_function: String,
    #[serde(default)]
    optimizer: String,
    #[serde(default)]
    feature_means: Vec<f32>,
    #[serde(default)]
    feature_stds: Vec<f32>,
    #[serde(default)]
    class_labels: Vec<String>,
    layers: Vec<SerializedLayerWeights>,
}

#[derive(Debug, Clone, Deserialize)]
struct TrainRequest {
    model_name: String,
    architecture_type: String,
    input_dim: usize,
    output_dim: usize,
    loss_function: String, // cross_entropy | mse | bce
    optimizer: String,     // adam | sgd
    epochs: usize,
    batch_size: usize,
    learning_rate: f64,
    layers: Vec<LayerSpec>,
    train_x: Vec<Vec<f32>>,
    train_y: Vec<f32>,
    val_x: Vec<Vec<f32>>,
    val_y: Vec<f32>,
    #[serde(default)]
    feature_means: Vec<f32>,
    #[serde(default)]
    feature_stds: Vec<f32>,
    #[serde(default)]
    class_labels: Vec<String>,
    #[serde(default)]
    initial_layers: Option<Vec<SerializedLayerWeights>>,
}

#[derive(Debug, Clone, Serialize)]
struct EpochMetricDto {
    epoch: usize,
    train_loss: f64,
    val_loss: f64,
    train_acc: f64,
    val_acc: f64,
    duration_ms: u128,
}

#[derive(Debug, Clone, Serialize)]
struct TrainResponse {
    ok: bool,
    actual_backend: String,
    used_vulkan: bool,
    error: Option<String>,
    metrics_history: Vec<EpochMetricDto>,
    checkpoint: Option<ModelCheckpointPayload>,
}

#[derive(Debug, Clone, Serialize)]
struct InferenceResponse {
    ok: bool,
    actual_backend: String,
    used_vulkan: bool,
    outputs: Vec<f32>,
    output_shape: Vec<usize>,
    latency_ms: f64,
    error: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
struct ProbeResponse {
    ok: bool,
    burn_version: String,
    vulkan_wgpu_ready: bool,
    flex_cpu_ready: bool,
    cubecl_ready: bool,
    onnx_ir_ready: bool,
    compiled_onnx_models: Vec<String>,
    active_backend: String,
    detail: String,
}

#[derive(Module, Debug)]
struct DynamicBlock {
    linear: Linear,
    conv1d: Option<Conv1d>,
    norm: Option<LayerNorm>,
    #[module(skip)]
    layer_type: String,
    #[module(skip)]
    activation: String,
    #[module(skip)]
    in_features: usize,
    #[module(skip)]
    out_features: usize,
    #[module(skip)]
    use_residual: bool,
}

impl DynamicBlock {
    fn from_spec(spec: &LayerSpec, device: &Device) -> Self {
        let ltype = spec.layer_type.to_lowercase();
        let linear = LinearConfig::new(spec.in_features, spec.out_features).init(device);
        let conv1d = if ltype == "conv1d" {
            let k = spec.kernel_size.max(1);
            Some(
                Conv1dConfig::new(1, 1, k)
                    .with_padding(PaddingConfig1d::Same)
                    .init(device),
            )
        } else {
            None
        };
        let norm = if spec.use_norm || ltype == "layernorm" {
            Some(LayerNormConfig::new(spec.out_features).init(device))
        } else {
            None
        };
        Self {
            linear,
            conv1d,
            norm,
            layer_type: ltype,
            activation: spec.activation.to_lowercase(),
            in_features: spec.in_features,
            out_features: spec.out_features,
            use_residual: spec.use_residual || spec.layer_type.eq_ignore_ascii_case("residual"),
        }
    }

    fn forward(&self, x: Tensor<2>) -> Tensor<2> {
        let [batch, _feats] = x.dims();
        let mut h = if let Some(ref conv) = self.conv1d {
            let seq = x.clone().reshape([batch, 1, self.in_features]);
            let c = conv.forward(seq).reshape([batch, self.in_features]);
            self.linear.forward(c)
        } else {
            self.linear.forward(x.clone())
        };

        if let Some(ref n) = self.norm {
            h = n.forward(h);
        }

        if self.use_residual && self.in_features == self.out_features {
            h = h + x;
        }

        match self.activation.as_str() {
            "relu" => relu(h),
            "gelu" => gelu(h),
            "tanh" => tanh(h),
            "sigmoid" => sigmoid(h),
            _ => h,
        }
    }
}

#[derive(Module, Debug)]
struct DynamicBurnNet {
    blocks: Vec<DynamicBlock>,
}

impl DynamicBurnNet {
    fn new(specs: &[LayerSpec], device: &Device) -> Self {
        let blocks = specs.iter().map(|s| DynamicBlock::from_spec(s, device)).collect();
        Self { blocks }
    }

    fn forward(&self, mut x: Tensor<2>) -> Tensor<2> {
        for b in &self.blocks {
            x = b.forward(x);
        }
        x
    }

    fn load_serialized(&mut self, layers: &[SerializedLayerWeights], device: &Device) {
        for (block, saved) in self.blocks.iter_mut().zip(layers.iter()) {
            let w_len = saved.in_features * saved.out_features;
            if saved.weights.len() == w_len && saved.biases.len() == saved.out_features {
                let w_tensor: Tensor<2> = Tensor::from_data(
                    TensorData::new(saved.weights.clone(), [saved.in_features, saved.out_features]),
                    device,
                );
                let b_tensor: Tensor<1> = Tensor::from_data(
                    TensorData::new(saved.biases.clone(), [saved.out_features]),
                    device,
                );
                let w_id = block.linear.weight.id;
                block.linear.weight = Param::initialized(w_id, w_tensor);
                let bias_id = block.linear.bias.as_ref().map(|b| b.id);
                block.linear.bias = Some(match bias_id {
                    Some(id) => Param::initialized(id, b_tensor),
                    None => Param::from_tensor(b_tensor),
                });
                if let Some(ref conv) = block.conv1d {
                    let _ = conv;
                }
            }
        }
    }

    fn export_layers(&self) -> Vec<SerializedLayerWeights> {
        self.blocks
            .iter()
            .map(|b| {
                let w_data = b
                    .linear
                    .weight
                    .val()
                    .into_data()
                    .to_vec::<f32>()
                    .unwrap_or_default();
                let b_data = b
                    .linear
                    .bias
                    .as_ref()
                    .and_then(|bias| bias.val().into_data().to_vec::<f32>().ok())
                    .unwrap_or_else(|| vec![0.0; b.out_features]);
                SerializedLayerWeights {
                    layer_type: b.layer_type.clone(),
                    in_features: b.in_features,
                    out_features: b.out_features,
                    activation: b.activation.clone(),
                    kernel_size: if b.conv1d.is_some() { 3 } else { 1 },
                    use_norm: b.norm.is_some(),
                    use_residual: b.use_residual,
                    weights: w_data,
                    biases: b_data,
                }
            })
            .collect()
    }
}

fn select_device(prefer_vulkan: bool, for_training: bool) -> (Device, String, bool) {
    if prefer_vulkan {
        let probe = panic::catch_unwind(|| {
            let dev = Device::wgpu(Default::default());
            let t: Tensor<1> = Tensor::from_floats([1.0f32, 2.0f32], &dev);
            let _ = t.into_data();
            dev
        });
        if let Ok(base_dev) = probe {
            let final_dev = if for_training {
                base_dev.autodiff()
            } else {
                base_dev
            };
            return (final_dev, "Burn Vulkan (WGPU)".to_string(), true);
        }
    }

    let flex_base = Device::flex();
    let final_dev = if for_training {
        flex_base.autodiff()
    } else {
        flex_base
    };
    (final_dev, "Burn Flex CPU".to_string(), false)
}

fn flatten_batch(rows: &[Vec<f32>], input_dim: usize, device: &Device) -> Tensor<2> {
    let n = rows.len().max(1);
    let mut flat = Vec::with_capacity(n * input_dim);
    for r in rows {
        for c in 0..input_dim {
            flat.push(*r.get(c).unwrap_or(&0.0));
        }
    }
    Tensor::from_data(TensorData::new(flat, [n, input_dim]), device)
}

fn eval_split(
    model: &DynamicBurnNet,
    x_rows: &[Vec<f32>],
    y_vals: &[f32],
    input_dim: usize,
    output_dim: usize,
    loss_fn: &str,
    device: &Device,
) -> (f64, f64) {
    if x_rows.is_empty() {
        return (0.0, 0.0);
    }
    let x = flatten_batch(x_rows, input_dim, device);
    let logits = model.forward(x);
    let n = x_rows.len();
    let probs_or_vals = logits
        .clone()
        .into_data()
        .to_vec::<f32>()
        .unwrap_or_else(|_| vec![0.0; n * output_dim]);

    let mut total_loss = 0.0f64;
    let mut correct = 0usize;
    let is_cls = loss_fn != "mse" && output_dim > 1;
    let is_bce = loss_fn == "bce" || (loss_fn != "mse" && output_dim == 1);

    for i in 0..n {
        let base = i * output_dim;
        if is_cls {
            let target = (y_vals.get(i).copied().unwrap_or(0.0).round() as usize).min(output_dim - 1);
            let mut max_v = f32::NEG_INFINITY;
            let mut pred_idx = 0usize;
            for j in 0..output_dim {
                let v = probs_or_vals[base + j];
                if v > max_v {
                    max_v = v;
                    pred_idx = j;
                }
            }
            let sum_exp: f64 = (0..output_dim)
                .map(|j| ((probs_or_vals[base + j] - max_v) as f64).exp())
                .sum();
            let p_target = (((probs_or_vals[base + target] - max_v) as f64).exp() / sum_exp.max(1e-12)).max(1e-12);
            total_loss += -p_target.ln();
            if pred_idx == target {
                correct += 1;
            }
        } else if is_bce {
            let z = probs_or_vals[base] as f64;
            let p = 1.0 / (1.0 + (-z.clamp(-30.0, 30.0)).exp());
            let y = y_vals.get(i).copied().unwrap_or(0.0) as f64;
            total_loss += -(y * p.max(1e-9).ln() + (1.0 - y) * (1.0 - p).max(1e-9).ln());
            if (p >= 0.5 && y >= 0.5) || (p < 0.5 && y < 0.5) {
                correct += 1;
            }
        } else {
            let pred = probs_or_vals[base] as f64;
            let y = y_vals.get(i).copied().unwrap_or(0.0) as f64;
            let diff = pred - y;
            total_loss += diff * diff;
        }
    }

    let avg_loss = total_loss / (n as f64);
    let acc = if is_cls || is_bce {
        correct as f64 / (n as f64)
    } else {
        0.0
    };
    (avg_loss, acc)
}

fn train_internal(req: TrainRequest, prefer_vulkan: bool) -> TrainResponse {
    let (device, backend_name, used_vulkan) = select_device(prefer_vulkan, true);
    let mut model = DynamicBurnNet::new(&req.layers, &device);
    if let Some(ref init) = req.initial_layers {
        model.load_serialized(init, &device);
    }

    let mut adam_opt = AdamConfig::new().init();
    let mut sgd_opt = SgdConfig::new().init();
    let use_sgd = req.optimizer.eq_ignore_ascii_case("sgd");
    let use_cls = req.loss_function != "mse" && req.output_dim > 1;
    let ce_loss = CrossEntropyLossConfig::new().init(&device);
    let mse_loss = MseLoss::new();

    let n_train = req.train_x.len();
    let bs = req.batch_size.max(1).min(n_train.max(1));
    let mut history = Vec::with_capacity(req.epochs);

    for epoch in 1..=req.epochs.max(1) {
        let t0 = Instant::now();
        let mut start = 0usize;
        while start < n_train {
            let end = (start + bs).min(n_train);
            let batch_x = flatten_batch(&req.train_x[start..end], req.input_dim, &device);
            let logits = model.forward(batch_x);
            let loss: Tensor<1> = if use_cls {
                let targets: Vec<i32> = req.train_y[start..end]
                    .iter()
                    .map(|&v| (v.round() as i32).clamp(0, (req.output_dim as i32) - 1))
                    .collect();
                let target_t: Tensor<1, Int> =
                    Tensor::from_data(TensorData::new(targets, [end - start]), &device);
                ce_loss.forward(logits, target_t)
            } else {
                let targets: Vec<f32> = req.train_y[start..end].to_vec();
                let target_t: Tensor<2> =
                    Tensor::from_data(TensorData::new(targets, [end - start, 1]), &device);
                let pred = if req.loss_function == "bce" {
                    sigmoid(logits)
                } else {
                    logits
                };
                mse_loss.forward(pred, target_t, Reduction::Mean)
            };

            let grads = loss.backward();
            let grads_params = GradientsParams::from_grads(grads, &model);
            model = if use_sgd {
                sgd_opt.step(req.learning_rate, model, grads_params)
            } else {
                adam_opt.step(req.learning_rate, model, grads_params)
            };
            start = end;
        }

        let (tr_loss, tr_acc) = eval_split(
            &model,
            &req.train_x,
            &req.train_y,
            req.input_dim,
            req.output_dim,
            &req.loss_function,
            &device,
        );
        let (va_loss, va_acc) = if req.val_x.is_empty() {
            (tr_loss, tr_acc)
        } else {
            eval_split(
                &model,
                &req.val_x,
                &req.val_y,
                req.input_dim,
                req.output_dim,
                &req.loss_function,
                &device,
            )
        };
        history.push(EpochMetricDto {
            epoch,
            train_loss: tr_loss,
            val_loss: va_loss,
            train_acc: tr_acc,
            val_acc: va_acc,
            duration_ms: t0.elapsed().as_millis(),
        });
    }

    let exported = model.export_layers();
    let ckpt = ModelCheckpointPayload {
        architecture_type: req.architecture_type,
        input_dim: req.input_dim,
        output_dim: req.output_dim,
        loss_function: req.loss_function,
        optimizer: req.optimizer,
        feature_means: req.feature_means,
        feature_stds: req.feature_stds,
        class_labels: req.class_labels,
        layers: exported,
    };

    TrainResponse {
        ok: true,
        actual_backend: backend_name,
        used_vulkan,
        error: None,
        metrics_history: history,
        checkpoint: Some(ckpt),
    }
}

fn infer_internal(
    ckpt: ModelCheckpointPayload,
    inputs: Vec<f32>,
    shape: Vec<usize>,
    prefer_vulkan: bool,
) -> InferenceResponse {
    let t0 = Instant::now();
    let (device, backend_name, used_vulkan) = select_device(prefer_vulkan, false);
    let specs: Vec<LayerSpec> = ckpt
        .layers
        .iter()
        .map(|l| LayerSpec {
            layer_type: l.layer_type.clone(),
            in_features: l.in_features,
            out_features: l.out_features,
            activation: l.activation.clone(),
            kernel_size: l.kernel_size,
            use_norm: l.use_norm,
            use_residual: l.use_residual,
        })
        .collect();

    let mut model = DynamicBurnNet::new(&specs, &device);
    model.load_serialized(&ckpt.layers, &device);

    let in_dim = ckpt.input_dim.max(1);
    let batch = if shape.len() >= 2 {
        shape[0].max(1)
    } else {
        (inputs.len() / in_dim).max(1)
    };
    let mut normalized = Vec::with_capacity(batch * in_dim);
    for b in 0..batch {
        for c in 0..in_dim {
            let raw = *inputs.get(b * in_dim + c).unwrap_or(&0.0);
            let mean = *ckpt.feature_means.get(c).unwrap_or(&0.0);
            let std = *ckpt.feature_stds.get(c).unwrap_or(&1.0);
            let safe_std = if std.abs() < 1e-6 { 1.0 } else { std };
            normalized.push((raw - mean) / safe_std);
        }
    }

    let x: Tensor<2> = Tensor::from_data(TensorData::new(normalized, [batch, in_dim]), &device);
    let out = model.forward(x);
    let out_vec = out.into_data().to_vec::<f32>().unwrap_or_default();
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    InferenceResponse {
        ok: true,
        actual_backend: backend_name,
        used_vulkan,
        outputs: out_vec,
        output_shape: vec![batch, ckpt.output_dim],
        latency_ms: elapsed_ms,
        error: None,
    }
}

fn to_jstring(env: &mut JNIEnv, json: &str) -> jstring {
    env.new_string(json)
        .map(|s| s.into_raw())
        .unwrap_or(std::ptr::null_mut())
}

#[no_mangle]
pub extern "system" fn Java_com_example_execlab_runtime_BurnNativeBridge_nativeProbeRuntime(
    mut env: JNIEnv,
    _class: JClass,
    prefer_vulkan: jni::sys::jboolean,
) -> jstring {
    let _ = android_logger::init_once(
        android_logger::Config::default().with_max_level(log::LevelFilter::Info),
    );
    let want_vk = prefer_vulkan != 0;
    let res = panic::catch_unwind(|| {
        let vk_ok = panic::catch_unwind(|| {
            let dev = Device::wgpu(Default::default());
            let t: Tensor<1> = Tensor::from_floats([1.0f32, 2.0f32], &dev);
            let _ = t.into_data();
        })
        .is_ok();
        let active = if want_vk && vk_ok {
            "Burn Vulkan (WGPU)"
        } else {
            "Burn Flex CPU"
        };
        ProbeResponse {
            ok: true,
            burn_version: "0.22 (wgpu + cubecl + flex + onnx)".to_string(),
            vulkan_wgpu_ready: vk_ok,
            flex_cpu_ready: true,
            cubecl_ready: vk_ok,
            onnx_ir_ready: true,
            compiled_onnx_models: COMPILED_ONNX_MODELS.iter().map(|s| s.to_string()).collect(),
            active_backend: active.to_string(),
            detail: if vk_ok {
                "CubeCL JIT Vulkan compute via Burn WGPU initialized on arm64-v8a GPU.".to_string()
            } else {
                "Vulkan adapter unavailable; using Burn Flex pure-Rust CPU backend.".to_string()
            },
        }
    });
    let payload = match res {
        Ok(p) => serde_json::to_string(&p).unwrap_or_else(|e| format!("{{\"ok\":false,\"error\":\"{}\"}}", e)),
        Err(_) => "{\"ok\":false,\"burn_version\":\"0.22\",\"vulkan_wgpu_ready\":false,\"flex_cpu_ready\":false,\"cubecl_ready\":false,\"onnx_ir_ready\":true,\"compiled_onnx_models\":[],\"active_backend\":\"Unavailable\",\"detail\":\"Native panic during probe\"}".to_string(),
    };
    to_jstring(&mut env, &payload)
}

#[no_mangle]
pub extern "system" fn Java_com_example_execlab_runtime_BurnNativeBridge_nativeTrainModel(
    mut env: JNIEnv,
    _class: JClass,
    request_json: JString,
    prefer_vulkan: jni::sys::jboolean,
) -> jstring {
    let req_str: String = match env.get_string(&request_json) {
        Ok(s) => s.into(),
        Err(e) => {
            let msg = format!("{{\"ok\":false,\"error\":\"Invalid request string: {}\"}}", e);
            return to_jstring(&mut env, &msg);
        }
    };
    let want_vk = prefer_vulkan != 0;
    let outcome = panic::catch_unwind(|| match serde_json::from_str::<TrainRequest>(&req_str) {
        Ok(req) => train_internal(req, want_vk),
        Err(e) => TrainResponse {
            ok: false,
            actual_backend: "Error".to_string(),
            used_vulkan: false,
            error: Some(format!("Invalid training JSON: {}", e)),
            metrics_history: vec![],
            checkpoint: None,
        },
    });
    let resp_json = match outcome {
        Ok(r) => serde_json::to_string(&r).unwrap_or_else(|e| format!("{{\"ok\":false,\"error\":\"{}\"}}", e)),
        Err(_) => "{\"ok\":false,\"actual_backend\":\"Error\",\"used_vulkan\":false,\"error\":\"Rust Burn training panic\"}".to_string(),
    };
    to_jstring(&mut env, &resp_json)
}

#[no_mangle]
pub extern "system" fn Java_com_example_execlab_runtime_BurnNativeBridge_nativeRunInference(
    mut env: JNIEnv,
    _class: JClass,
    weights_json: JString,
    input_floats: JFloatArray,
    input_shape: JIntArray,
    prefer_vulkan: jni::sys::jboolean,
) -> jstring {
    let weights_str: String = match env.get_string(&weights_json) {
        Ok(s) => s.into(),
        Err(e) => {
            let msg = format!("{{\"ok\":false,\"error\":\"Invalid weights JSON: {}\"}}", e);
            return to_jstring(&mut env, &msg);
        }
    };
    let in_len = env.get_array_length(&input_floats).unwrap_or(0).max(0) as usize;
    let mut floats = vec![0.0f32; in_len];
    if in_len > 0 {
        let _ = env.get_float_array_region(&input_floats, 0, &mut floats);
    }
    let shape_len = env.get_array_length(&input_shape).unwrap_or(0).max(0) as usize;
    let mut shape_i32 = vec![0i32; shape_len];
    if shape_len > 0 {
        let _ = env.get_int_array_region(&input_shape, 0, &mut shape_i32);
    }
    let shape_usize: Vec<usize> = shape_i32.into_iter().map(|v| v.max(1) as usize).collect();
    let want_vk = prefer_vulkan != 0;

    let outcome = panic::catch_unwind(|| match serde_json::from_str::<ModelCheckpointPayload>(&weights_str) {
        Ok(ckpt) => infer_internal(ckpt, floats, shape_usize, want_vk),
        Err(e) => InferenceResponse {
            ok: false,
            actual_backend: "Error".to_string(),
            used_vulkan: false,
            outputs: vec![],
            output_shape: vec![],
            latency_ms: 0.0,
            error: Some(format!("Invalid weights payload: {}", e)),
        },
    });
    let resp_json = match outcome {
        Ok(r) => serde_json::to_string(&r).unwrap_or_else(|e| format!("{{\"ok\":false,\"error\":\"{}\"}}", e)),
        Err(_) => "{\"ok\":false,\"actual_backend\":\"Error\",\"used_vulkan\":false,\"error\":\"Rust Burn inference panic\"}".to_string(),
    };
    to_jstring(&mut env, &resp_json)
}

#[derive(Debug, Clone, Serialize)]
struct StoreExportResponse {
    ok: bool,
    output_path: String,
    format: String,
    error: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
struct TokenizeResponse {
    ok: bool,
    ids: Vec<u32>,
    tokens: Vec<String>,
    attention_mask: Vec<u32>,
    error: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
struct DecodeResponse {
    ok: bool,
    text: String,
    error: Option<String>,
}

#[no_mangle]
pub extern "system" fn Java_com_example_execlab_runtime_BurnNativeBridge_nativeExportModelFile(
    mut env: JNIEnv,
    _class: JClass,
    weights_json: JString,
    output_path: JString,
    format: JString,
    prefer_vulkan: jni::sys::jboolean,
) -> jstring {
    let weights_str: String = match env.get_string(&weights_json) {
        Ok(s) => s.into(),
        Err(e) => {
            let msg = format!("{{\"ok\":false,\"error\":\"Invalid weights JSON: {}\"}}", e);
            return to_jstring(&mut env, &msg);
        }
    };
    let out_path: String = match env.get_string(&output_path) {
        Ok(s) => s.into(),
        Err(e) => {
            let msg = format!("{{\"ok\":false,\"error\":\"Invalid output path: {}\"}}", e);
            return to_jstring(&mut env, &msg);
        }
    };
    let fmt: String = env
        .get_string(&format)
        .map(Into::into)
        .unwrap_or_else(|_| "safetensors".to_string());
    let want_vk = prefer_vulkan != 0;

    let outcome = panic::catch_unwind(|| {
        let ckpt = match serde_json::from_str::<ModelCheckpointPayload>(&weights_str) {
            Ok(c) => c,
            Err(e) => {
                return StoreExportResponse {
                    ok: false,
                    output_path: out_path.clone(),
                    format: fmt.clone(),
                    error: Some(format!("Invalid weights payload: {}", e)),
                };
            }
        };
        let (device, _, _) = select_device(want_vk, false);
        let specs: Vec<LayerSpec> = ckpt
            .layers
            .iter()
            .map(|l| LayerSpec {
                layer_type: l.layer_type.clone(),
                in_features: l.in_features,
                out_features: l.out_features,
                activation: l.activation.clone(),
                kernel_size: l.kernel_size,
                use_norm: l.use_norm,
                use_residual: l.use_residual,
            })
            .collect();
        let mut model = DynamicBurnNet::new(&specs, &device);
        model.load_serialized(&ckpt.layers, &device);

        let is_bpk = fmt.eq_ignore_ascii_case("burnpack") || fmt.eq_ignore_ascii_case("bpk");
        let save_res = if is_bpk {
            let mut store = BurnpackStore::from_file(&out_path);
            model.save_into(&mut store).map_err(|e| format!("{:?}", e))
        } else {
            let mut store = SafetensorsStore::from_file(&out_path);
            model.save_into(&mut store).map_err(|e| format!("{:?}", e))
        };

        match save_res {
            Ok(_) => StoreExportResponse {
                ok: true,
                output_path: out_path.clone(),
                format: if is_bpk { "burnpack" } else { "safetensors" }.to_string(),
                error: None,
            },
            Err(e) => StoreExportResponse {
                ok: false,
                output_path: out_path.clone(),
                format: fmt.clone(),
                error: Some(e),
            },
        }
    });

    let resp_json = match outcome {
        Ok(r) => serde_json::to_string(&r).unwrap_or_else(|e| format!("{{\"ok\":false,\"error\":\"{}\"}}", e)),
        Err(_) => "{\"ok\":false,\"output_path\":\"\",\"format\":\"error\",\"error\":\"Rust burn-store export panic\"}".to_string(),
    };
    to_jstring(&mut env, &resp_json)
}

#[no_mangle]
pub extern "system" fn Java_com_example_execlab_runtime_BurnNativeBridge_nativeTokenizeText(
    mut env: JNIEnv,
    _class: JClass,
    tokenizer_source: JString,
    is_file_path: jni::sys::jboolean,
    text: JString,
    add_special_tokens: jni::sys::jboolean,
) -> jstring {
    let source_str: String = match env.get_string(&tokenizer_source) {
        Ok(s) => s.into(),
        Err(e) => {
            let msg = format!("{{\"ok\":false,\"ids\":[],\"tokens\":[],\"attention_mask\":[],\"error\":\"Invalid tokenizer source: {}\"}}", e);
            return to_jstring(&mut env, &msg);
        }
    };
    let text_str: String = match env.get_string(&text) {
        Ok(s) => s.into(),
        Err(e) => {
            let msg = format!("{{\"ok\":false,\"ids\":[],\"tokens\":[],\"attention_mask\":[],\"error\":\"Invalid input text: {}\"}}", e);
            return to_jstring(&mut env, &msg);
        }
    };
    let from_file = is_file_path != 0;
    let add_special = add_special_tokens != 0;

    let outcome = panic::catch_unwind(|| {
        let tok_res = if from_file {
            Tokenizer::from_file(&source_str)
        } else {
            Tokenizer::from_bytes(source_str.as_bytes())
        };
        let tokenizer = match tok_res {
            Ok(t) => t,
            Err(e) => {
                return TokenizeResponse {
                    ok: false,
                    ids: vec![],
                    tokens: vec![],
                    attention_mask: vec![],
                    error: Some(format!("Failed loading tokenizer: {}", e)),
                };
            }
        };
        match tokenizer.encode(text_str, add_special) {
            Ok(enc) => TokenizeResponse {
                ok: true,
                ids: enc.get_ids().to_vec(),
                tokens: enc.get_tokens().to_vec(),
                attention_mask: enc.get_attention_mask().to_vec(),
                error: None,
            },
            Err(e) => TokenizeResponse {
                ok: false,
                ids: vec![],
                tokens: vec![],
                attention_mask: vec![],
                error: Some(format!("Tokenize failed: {}", e)),
            },
        }
    });

    let resp_json = match outcome {
        Ok(r) => serde_json::to_string(&r).unwrap_or_else(|e| format!("{{\"ok\":false,\"error\":\"{}\"}}", e)),
        Err(_) => "{\"ok\":false,\"ids\":[],\"tokens\":[],\"attention_mask\":[],\"error\":\"Rust tokenizer panic\"}".to_string(),
    };
    to_jstring(&mut env, &resp_json)
}

#[no_mangle]
pub extern "system" fn Java_com_example_execlab_runtime_BurnNativeBridge_nativeDecodeTokens(
    mut env: JNIEnv,
    _class: JClass,
    tokenizer_source: JString,
    is_file_path: jni::sys::jboolean,
    token_ids: JIntArray,
    skip_special_tokens: jni::sys::jboolean,
) -> jstring {
    let source_str: String = match env.get_string(&tokenizer_source) {
        Ok(s) => s.into(),
        Err(e) => {
            let msg = format!("{{\"ok\":false,\"text\":\"\",\"error\":\"Invalid tokenizer source: {}\"}}", e);
            return to_jstring(&mut env, &msg);
        }
    };
    let len = env.get_array_length(&token_ids).unwrap_or(0).max(0) as usize;
    let mut ids_i32 = vec![0i32; len];
    if len > 0 {
        let _ = env.get_int_array_region(&token_ids, 0, &mut ids_i32);
    }
    let ids_u32: Vec<u32> = ids_i32.into_iter().map(|v| v.max(0) as u32).collect();
    let from_file = is_file_path != 0;
    let skip_special = skip_special_tokens != 0;

    let outcome = panic::catch_unwind(|| {
        let tok_res = if from_file {
            Tokenizer::from_file(&source_str)
        } else {
            Tokenizer::from_bytes(source_str.as_bytes())
        };
        let tokenizer = match tok_res {
            Ok(t) => t,
            Err(e) => {
                return DecodeResponse {
                    ok: false,
                    text: String::new(),
                    error: Some(format!("Failed loading tokenizer: {}", e)),
                };
            }
        };
        match tokenizer.decode(&ids_u32, skip_special) {
            Ok(decoded) => DecodeResponse {
                ok: true,
                text: decoded,
                error: None,
            },
            Err(e) => DecodeResponse {
                ok: false,
                text: String::new(),
                error: Some(format!("Decode failed: {}", e)),
            },
        }
    });

    let resp_json = match outcome {
        Ok(r) => serde_json::to_string(&r).unwrap_or_else(|e| format!("{{\"ok\":false,\"error\":\"{}\"}}", e)),
        Err(_) => "{\"ok\":false,\"text\":\"\",\"error\":\"Rust decode panic\"}".to_string(),
    };
    to_jstring(&mut env, &resp_json)
}

#[derive(Debug, Clone, Serialize)]
struct OnnxTensorSpecDto {
    name: String,
    tensor_type: String,
}

#[derive(Debug, Clone, Serialize)]
struct OnnxNodeSpecDto {
    name: String,
    op_type: String,
}

#[derive(Debug, Clone, Serialize)]
struct OnnxInspectResponse {
    ok: bool,
    path: String,
    inputs: Vec<OnnxTensorSpecDto>,
    outputs: Vec<OnnxTensorSpecDto>,
    node_count: usize,
    nodes_preview: Vec<OnnxNodeSpecDto>,
    compiled_onnx_models: Vec<String>,
    error: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
struct CubeClComputeResponse {
    ok: bool,
    backend: String,
    used_vulkan: bool,
    cubecl_jit_active: bool,
    matrix_dim: usize,
    latency_ms: f64,
    checksum: f32,
    error: Option<String>,
}

#[no_mangle]
pub extern "system" fn Java_com_example_execlab_runtime_BurnNativeBridge_nativeInspectOnnxModel(
    mut env: JNIEnv,
    _class: JClass,
    onnx_path: JString,
) -> jstring {
    let path_str: String = match env.get_string(&onnx_path) {
        Ok(s) => s.into(),
        Err(e) => {
            let msg = format!("{{\"ok\":false,\"error\":\"Invalid ONNX path: {}\"}}", e);
            return to_jstring(&mut env, &msg);
        }
    };
    let compiled: Vec<String> = COMPILED_ONNX_MODELS.iter().map(|s| s.to_string()).collect();

    let outcome = panic::catch_unwind(|| match OnnxGraphBuilder::new().parse_file(&path_str) {
        Ok(graph) => {
            let inputs = graph
                .inputs
                .iter()
                .map(|i| OnnxTensorSpecDto {
                    name: i.name.clone(),
                    tensor_type: format!("{:?}", i.ty),
                })
                .collect();
            let outputs = graph
                .outputs
                .iter()
                .map(|o| OnnxTensorSpecDto {
                    name: o.name.clone(),
                    tensor_type: format!("{:?}", o.ty),
                })
                .collect();
            let node_count = graph.nodes.len();
            let nodes_preview = graph
                .nodes
                .iter()
                .take(64)
                .map(|n| {
                    let dbg = format!("{:?}", n);
                    let op = dbg.split('(').next().unwrap_or("Node").trim().to_string();
                    OnnxNodeSpecDto {
                        name: n.name().to_string(),
                        op_type: op,
                    }
                })
                .collect();
            OnnxInspectResponse {
                ok: true,
                path: path_str.clone(),
                inputs,
                outputs,
                node_count,
                nodes_preview,
                compiled_onnx_models: compiled.clone(),
                error: None,
            }
        }
        Err(e) => OnnxInspectResponse {
            ok: false,
            path: path_str.clone(),
            inputs: vec![],
            outputs: vec![],
            node_count: 0,
            nodes_preview: vec![],
            compiled_onnx_models: compiled.clone(),
            error: Some(format!("Failed parsing ONNX graph: {:?}", e)),
        },
    });

    let resp_json = match outcome {
        Ok(r) => serde_json::to_string(&r).unwrap_or_else(|e| format!("{{\"ok\":false,\"error\":\"{}\"}}", e)),
        Err(_) => "{\"ok\":false,\"error\":\"Rust onnx-ir inspection panic\"}".to_string(),
    };
    to_jstring(&mut env, &resp_json)
}

#[no_mangle]
pub extern "system" fn Java_com_example_execlab_runtime_BurnNativeBridge_nativeRunCubeClCompute(
    mut env: JNIEnv,
    _class: JClass,
    prefer_vulkan: jni::sys::jboolean,
    matrix_dim: jni::sys::jint,
) -> jstring {
    let want_vk = prefer_vulkan != 0;
    let dim = matrix_dim.clamp(8, 512) as usize;
    let _cubecl_linked = std::any::type_name::<_burn_cubecl::ExecutionError>();

    let outcome = panic::catch_unwind(|| {
        let (device, backend_name, used_vulkan) = select_device(want_vk, false);
        let t0 = Instant::now();
        let n_elems = dim * dim;
        let a_data: Vec<f32> = (0..n_elems).map(|i| ((i % 17) as f32) * 0.01).collect();
        let b_data: Vec<f32> = (0..n_elems).map(|i| ((i % 13) as f32) * 0.01).collect();
        let a: Tensor<2> = Tensor::from_data(TensorData::new(a_data, [dim, dim]), &device);
        let b: Tensor<2> = Tensor::from_data(TensorData::new(b_data, [dim, dim]), &device);
        let fused = gelu(a.matmul(b) + 0.1f32);
        let sum_val = fused
            .sum()
            .into_data()
            .to_vec::<f32>()
            .ok()
            .and_then(|v| v.first().copied())
            .unwrap_or(0.0);
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        CubeClComputeResponse {
            ok: true,
            backend: if used_vulkan {
                format!("CubeCL WGPU Vulkan ({})", backend_name)
            } else {
                backend_name
            },
            used_vulkan,
            cubecl_jit_active: used_vulkan,
            matrix_dim: dim,
            latency_ms: elapsed_ms,
            checksum: sum_val,
            error: None,
        }
    });

    let resp_json = match outcome {
        Ok(r) => serde_json::to_string(&r).unwrap_or_else(|e| format!("{{\"ok\":false,\"error\":\"{}\"}}", e)),
        Err(_) => "{\"ok\":false,\"used_vulkan\":false,\"cubecl_jit_active\":false,\"error\":\"CubeCL compute panic\"}".to_string(),
    };
    to_jstring(&mut env, &resp_json)
}


