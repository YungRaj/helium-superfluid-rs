use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let cpp_dir = manifest_dir.join("cpp");
    let src = cpp_dir.join("helium_kernels.cpp");
    let hdr = cpp_dir.join("helium_kernels.h");
    let metal_src = cpp_dir.join("helium_metal.mm");
    let cuda_src = cpp_dir.join("helium_cuda.cu");
    let tpu_src = cpp_dir.join("helium_tpu.cpp");

    println!("cargo:rerun-if-changed={}", src.display());
    println!("cargo:rerun-if-changed={}", hdr.display());
    println!("cargo:rerun-if-changed={}", metal_src.display());
    println!("cargo:rerun-if-changed={}", cuda_src.display());
    println!("cargo:rerun-if-changed={}", tpu_src.display());
    println!("cargo:rerun-if-changed={}", cpp_dir.join("helium_cuda_trainer.cuh").display());
    println!("cargo:rerun-if-changed={}", cpp_dir.join("helium_cuda_dense_infer.cuh").display());
    println!("cargo:rerun-if-changed={}", cpp_dir.join("helium_attn_mma.cuh").display());
    println!("cargo:rerun-if-changed={}", cpp_dir.join("helium_gpu_compat.h").display());
    for f in ["helium_qlora.cu", "helium_qlora.cuh", "helium_qlora_api.h", "helium_qlora_ref.h", "helium_fp4.cuh", "helium_stream.h"] {
        println!("cargo:rerun-if-changed={}", cpp_dir.join(f).display());
    }
    // Qwen3-MoE GPU training runtime (helium_moe_ops.*).
    for f in ["helium_moe_ops.cu", "helium_moe_ops.cuh", "helium_moe_ops_api.h"] {
        println!("cargo:rerun-if-changed={}", cpp_dir.join(f).display());
    }
    // GPU inference kernels (paged KV cache, decode/prefill attention, sampling: helium_decode.*).
    for f in ["helium_decode.cu", "helium_decode_attn.cuh", "helium_decode_api.h"] {
        println!("cargo:rerun-if-changed={}", cpp_dir.join(f).display());
    }
    // DeepSeek-V3 / DeepSeek-V4 fused CUDA kernels (helium_deepseek.*).
    for f in ["helium_deepseek.cu", "helium_deepseek.cuh", "helium_deepseek_api.h"] {
        println!("cargo:rerun-if-changed={}", cpp_dir.join(f).display());
    }
    println!("cargo:rerun-if-env-changed=HSF_CUDA_ARCH_FLAGS");
    println!("cargo:rerun-if-env-changed=HSF_CUDA_STUBS");
    println!("cargo:rerun-if-env-changed=HSF_ROCM_ARCH");
    println!("cargo:rerun-if-env-changed=HIPCC");

    let compiler = env::var("CXX").unwrap_or_else(|_| {
        for cand in [
            "/opt/homebrew/opt/llvm/bin/clang++",
            "clang++",
            "g++",
            "c++",
        ] {
            if Command::new(cand).arg("--version").output().is_ok() {
                return cand.to_string();
            }
        }
        "c++".to_string()
    });

    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let target_arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    let use_accelerate = env::var("CARGO_FEATURE_ACCELERATE").is_ok() && target_os == "macos";
    let use_metal = env::var("CARGO_FEATURE_METAL").is_ok() && target_os == "macos";
    // HSF_CUDA_STUBS=1: type-check / build a `cuda` or `rocm`-feature crate graph on a machine without nvcc/hipcc.
    let stubs = env::var("HSF_CUDA_STUBS").map_or(false, |v| v == "1");
    let use_rocm = env::var("CARGO_FEATURE_ROCM").is_ok() && !stubs;
    let use_cuda = !use_rocm && env::var("CARGO_FEATURE_CUDA").is_ok() && !stubs;
    let use_tpu = env::var("CARGO_FEATURE_TPU").is_ok();

    let mut objs = Vec::new();

    // 1. Core C++20 kernels
    let obj_core = out_dir.join("helium_kernels.o");
    let mut cmd = Command::new(&compiler);
    cmd.arg("-std=c++20")
        .arg("-O3")
        .arg("-fPIC")
        .arg("-fno-math-errno")
        .arg("-I")
        .arg(&cpp_dir)
        .arg("-c")
        .arg(&src)
        .arg("-o")
        .arg(&obj_core);

    if target_arch == "aarch64" {
        cmd.arg("-mcpu=native");
    } else if target_arch == "x86_64" {
        cmd.arg("-march=native");
    }
    if use_accelerate {
        cmd.arg("-DHELIUM_USE_ACCELERATE=1").arg("-DACCELERATE_NEW_LAPACK");
    }
    if use_metal {
        cmd.arg("-DHELIUM_USE_METAL=1");
    }
    if use_cuda || use_rocm {
        cmd.arg("-DHELIUM_USE_CUDA=1");
    }
    if use_rocm {
        cmd.arg("-DHELIUM_USE_ROCM=1");
    }
    if use_tpu {
        cmd.arg("-DHELIUM_USE_TPU=1");
    }
    assert!(cmd.status().expect("Failed to invoke C++ compiler").success(), "C++ compilation failed");
    objs.push(obj_core);

    // 2. Apple Metal backend (macOS)
    if use_metal {
        let obj_metal = out_dir.join("helium_metal.o");
        let mut mcmd = Command::new(&compiler);
        mcmd.arg("-std=c++20")
            .arg("-O3")
            .arg("-fPIC")
            .arg("-x")
            .arg("objective-c++")
            .arg("-I")
            .arg(&cpp_dir)
            .arg("-c")
            .arg(&metal_src)
            .arg("-o")
            .arg(&obj_metal);
        assert!(mcmd.status().expect("Failed to compile helium_metal.mm").success());
        objs.push(obj_metal);
    }

    // 3. Google TPU PJRT backend
    if use_tpu {
        let obj_tpu = out_dir.join("helium_tpu.o");
        let mut tcmd = Command::new(&compiler);
        tcmd.arg("-std=c++20")
            .arg("-O3")
            .arg("-fPIC")
            .arg("-I")
            .arg(&cpp_dir)
            .arg("-c")
            .arg(&tpu_src)
            .arg("-o")
            .arg(&obj_tpu);
        assert!(tcmd.status().expect("Failed to compile helium_tpu.cpp").success());
        objs.push(obj_tpu);
    }

    // 4. Nvidia CUDA backend
    if use_cuda {
        let obj_cuda = out_dir.join("helium_cuda.o");
        let nvcc = env::var("NVCC").unwrap_or_else(|_| {
            if PathBuf::from("/usr/local/cuda/bin/nvcc").exists() {
                "/usr/local/cuda/bin/nvcc".to_string()
            } else {
                "nvcc".to_string()
            }
        });
        // GPU targets: if HSF_CUDA_ARCH_FLAGS is unset, auto-detect the host GPU's compute capability
        // via nvidia-smi so we emit native SASS (e.g. sm_120 on Blackwell, sm_89 on L40S, sm_90 on H100,
        // sm_80 on A100) and cut nvcc build time ~3x. Fallback when no GPU is visible: sm_80 + PTX.
        let arch_flags: Vec<String> = match env::var("HSF_CUDA_ARCH_FLAGS") {
            Ok(s) if !s.trim().is_empty() => s.split_whitespace().map(str::to_string).collect(),
            _ => {
                let detected = Command::new("nvidia-smi")
                    .args(["--query-gpu=compute_cap", "--format=csv,noheader"])
                    .output()
                    .ok()
                    .filter(|o| o.status.success())
                    .and_then(|o| {
                        let txt = String::from_utf8_lossy(&o.stdout);
                        let mut caps: Vec<String> = txt
                            .lines()
                            .filter_map(|l| {
                                let parts: Vec<&str> = l.trim().split('.').collect();
                                if parts.len() == 2 && parts[0].chars().all(|c| c.is_ascii_digit()) && parts[1].chars().all(|c| c.is_ascii_digit()) {
                                    Some(format!("{}{}", parts[0], parts[1]))
                                } else {
                                    None
                                }
                            })
                            .collect();
                        caps.sort();
                        caps.dedup();
                        if caps.is_empty() { None } else { Some(caps) }
                    });
                match detected {
                    Some(caps) => caps
                        .into_iter()
                        .map(|cc| format!("-gencode=arch=compute_{cc},code=sm_{cc}"))
                        .collect(),
                    None => vec![
                        "-gencode=arch=compute_75,code=compute_75".into(),
                        "-gencode=arch=compute_80,code=sm_80".into(),
                        "-gencode=arch=compute_80,code=compute_80".into(),
                    ],
                }
            }
        };
        let mut ccmd = Command::new(&nvcc);
        ccmd.args(&arch_flags);
        ccmd.arg("-O3")
            .arg("-std=c++17")
            .arg("-Xcompiler")
            .arg("-fPIC")
            .arg("-I")
            .arg(&cpp_dir)
            .arg("-c")
            .arg(&cuda_src)
            .arg("-o")
            .arg(&obj_cuda);
        assert!(ccmd.status().expect("Failed to invoke nvcc").success());
        objs.push(obj_cuda);

        // QLoRA / MoE kernels (NF4 tensor-core GEMMs, LoRA, MoE routing + grouped experts): separate
        // translation unit, same arch flags.
        let obj_qlora = out_dir.join("helium_qlora.o");
        let mut qcmd = Command::new(&nvcc);
        qcmd.args(&arch_flags);
        qcmd.arg("-O3")
            .arg("-std=c++17")
            .arg("-Xcompiler")
            .arg("-fPIC")
            .arg("-I")
            .arg(&cpp_dir)
            .arg("-c")
            .arg(cpp_dir.join("helium_qlora.cu"))
            .arg("-o")
            .arg(&obj_qlora);
        assert!(qcmd.status().expect("Failed to invoke nvcc").success());
        objs.push(obj_qlora);

        // Qwen3-MoE GPU training runtime (device selection, norms/RoPE/CE/AdamW kernels, attention and
        // cuBLAS lm_head with per-device state): separate translation unit, same arch flags.
        let obj_mo = out_dir.join("helium_moe_ops.o");
        let mut mcmd = Command::new(&nvcc);
        mcmd.args(&arch_flags);
        mcmd.arg("-O3").arg("-std=c++17").arg("-Xcompiler").arg("-fPIC").arg("-I").arg(&cpp_dir).arg("-c");
        mcmd.arg(cpp_dir.join("helium_moe_ops.cu")).arg("-o").arg(&obj_mo);
        assert!(mcmd.status().expect("Failed to invoke nvcc").success());
        objs.push(obj_mo);

        // GPU inference kernels (paged KV cache, decode/prefill attention, sampling): separate
        // translation unit, same arch flags.
        let obj_dec = out_dir.join("helium_decode.o");
        let mut dcmd = Command::new(&nvcc);
        dcmd.args(&arch_flags);
        dcmd.arg("-O3").arg("-std=c++17").arg("-Xcompiler").arg("-fPIC").arg("-I").arg(&cpp_dir).arg("-c");
        dcmd.arg(cpp_dir.join("helium_decode.cu")).arg("-o").arg(&obj_dec);
        assert!(dcmd.status().expect("Failed to invoke nvcc").success());
        objs.push(obj_dec);

        // DeepSeek-V3 / DeepSeek-V4 fused kernels (Sinkhorn-Knopp mHC, sqrtsoftplus/hash routing, CSA attention).
        let obj_ds = out_dir.join("helium_deepseek.o");
        let mut dscmd = Command::new(&nvcc);
        dscmd.args(&arch_flags);
        dscmd.arg("-O3").arg("-std=c++17").arg("-Xcompiler").arg("-fPIC").arg("-I").arg(&cpp_dir).arg("-c");
        dscmd.arg(cpp_dir.join("helium_deepseek.cu")).arg("-o").arg(&obj_ds);
        assert!(dscmd.status().expect("Failed to invoke nvcc").success());
        objs.push(obj_ds);
    } else if use_rocm {
        // 4b. AMD ROCm / HIP backend (MI300X gfx942, MI250X gfx90a, RDNA3 gfx1100, RDNA4 gfx1201)
        let hipcc = env::var("HIPCC").unwrap_or_else(|_| {
            if PathBuf::from("/opt/rocm/bin/hipcc").exists() {
                "/opt/rocm/bin/hipcc".to_string()
            } else {
                "hipcc".to_string()
            }
        });
        let rocm_archs: Vec<String> = match env::var("HSF_ROCM_ARCH") {
            Ok(s) if !s.trim().is_empty() => s
                .split(|c: char| c == ',' || c.is_whitespace())
                .filter(|x| !x.is_empty())
                .map(|a| format!("--offload-arch={a}"))
                .collect(),
            _ => {
                let enumerator = if PathBuf::from("/opt/rocm/bin/rocm_agent_enumerator").exists() {
                    "/opt/rocm/bin/rocm_agent_enumerator"
                } else {
                    "rocm_agent_enumerator"
                };
                let detected = Command::new(enumerator)
                    .output()
                    .ok()
                    .filter(|o| o.status.success())
                    .and_then(|o| {
                        let txt = String::from_utf8_lossy(&o.stdout);
                        let mut archs: Vec<String> = txt
                            .lines()
                            .map(str::trim)
                            .filter(|l| l.starts_with("gfx") && *l != "gfx000")
                            .map(str::to_string)
                            .collect();
                        archs.sort();
                        archs.dedup();
                        if archs.is_empty() { None } else { Some(archs) }
                    });
                match detected {
                    Some(archs) => archs.into_iter().map(|a| format!("--offload-arch={a}")).collect(),
                    None => vec!["--offload-arch=gfx942".into()],
                }
            }
        };
        let hip_units = [
            ("helium_cuda.cu", "helium_cuda.o"),
            ("helium_qlora.cu", "helium_qlora.o"),
            ("helium_moe_ops.cu", "helium_moe_ops.o"),
            ("helium_decode.cu", "helium_decode.o"),
            ("helium_deepseek.cu", "helium_deepseek.o"),
        ];
        println!("cargo:rerun-if-env-changed=HSF_USE_HIPBLASLT");
        println!("cargo:rerun-if-env-changed=HSF_ROCM_MFMA");
        let use_hipblaslt = env::var("HSF_USE_HIPBLASLT").as_deref() == Ok("1");
        let use_rocm_mfma = env::var("HSF_ROCM_MFMA").as_deref() == Ok("1");
        let hip_objs: Vec<PathBuf> = std::thread::scope(|s| {
            let handles: Vec<_> = hip_units
                .iter()
                .map(|&(src_name, obj_name)| {
                    let obj_path = out_dir.join(obj_name);
                    let hipcc = &hipcc;
                    let rocm_archs = &rocm_archs;
                    let cpp_dir = &cpp_dir;
                    s.spawn(move || {
                        let mut hcmd = Command::new(hipcc);
                        hcmd.args(rocm_archs);
                        hcmd.arg("-x")
                            .arg("hip")
                            .arg("-O3")
                            .arg("-std=c++17")
                            .arg("-fPIC")
                            .arg("-D__HIP_PLATFORM_AMD__")
                            .arg("-DHELIUM_USE_ROCM=1");
                        if use_hipblaslt {
                            hcmd.arg("-DHSF_USE_HIPBLASLT=1");
                        }
                        if use_rocm_mfma {
                            hcmd.arg("-DHSF_ROCM_MFMA=1");
                        }
                        hcmd.arg("-Wno-unused-result")
                            .arg("-Wno-pass-failed")
                            .arg("-I")
                            .arg(cpp_dir)
                            .arg("-c")
                            .arg(cpp_dir.join(src_name))
                            .arg("-o")
                            .arg(&obj_path);
                        assert!(
                            hcmd.status().unwrap_or_else(|e| panic!("Failed to invoke hipcc on {src_name}: {e}")).success(),
                            "hipcc compilation failed for {src_name}"
                        );
                        obj_path
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().expect("hipcc thread panicked")).collect()
        });
        objs.extend(hip_objs);
    } else {
        // Compile C++20 stubs for DeepSeek CUDA entry points so both non-CUDA builds and
        // HSF_CUDA_STUBS=1 --features cuda link cleanly with zero warnings.
        let obj_ds = out_dir.join("helium_deepseek.o");
        let mut dscmd = Command::new(&compiler);
        dscmd.arg("-std=c++20")
            .arg("-O3")
            .arg("-fPIC")
            .arg("-x")
            .arg("c++")
            .arg("-DHSF_CUDA_STUBS=1")
            .arg("-I")
            .arg(&cpp_dir)
            .arg("-c")
            .arg(cpp_dir.join("helium_deepseek.cu"))
            .arg("-o")
            .arg(&obj_ds);
        assert!(dscmd.status().expect("Failed to compile helium_deepseek.cu stubs").success());
        objs.push(obj_ds);
    }

    let lib = out_dir.join("libhelium_kernels.a");
    let mut ar = Command::new("ar");
    ar.arg("rcs").arg(&lib);
    for o in &objs {
        ar.arg(o);
    }
    assert!(ar.status().expect("Failed to invoke ar").success(), "ar failed");

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=helium_kernels");

    if target_os == "macos" {
        println!("cargo:rustc-link-lib=c++");
        if use_accelerate {
            println!("cargo:rustc-link-lib=framework=Accelerate");
        }
        if use_metal {
            println!("cargo:rustc-link-lib=framework=Metal");
            println!("cargo:rustc-link-lib=framework=Foundation");
        }
    } else {
        println!("cargo:rustc-link-lib=stdc++");
        println!("cargo:rustc-link-lib=pthread");
        println!("cargo:rustc-link-lib=dl");
    }

    if use_cuda {
        if PathBuf::from("/usr/local/cuda/lib64").exists() {
            println!("cargo:rustc-link-search=native=/usr/local/cuda/lib64");
        }
        println!("cargo:rustc-link-lib=cudart");
        println!("cargo:rustc-link-lib=cublas");
        println!("cargo:rustc-link-lib=cublasLt");
    } else if use_rocm {
        if PathBuf::from("/opt/rocm/lib").exists() {
            println!("cargo:rustc-link-search=native=/opt/rocm/lib");
        }
        println!("cargo:rustc-link-lib=amdhip64");
        println!("cargo:rustc-link-lib=hipblas");
        if env::var("HSF_USE_HIPBLASLT").as_deref() == Ok("1") {
            println!("cargo:rustc-link-lib=hipblaslt");
        }
    }
}
