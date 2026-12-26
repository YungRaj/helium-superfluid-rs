//! Helium Superfluid (`helium`) unified CLI binary.
//! Provides end-to-end commands for tokenization, dataset preparation, CPT packing,
//! custom architecture initialization, pretraining, SFT, LoRA, DPO, GRPO RL, RAG,
//! HuggingFace export, OpenAI-compatible serving, agentic execution, and preflight checks.

mod args;
mod bench;
mod cmd_data;
mod cmd_infer;
mod cmd_train;
mod moe;

use std::env;

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        args::print_usage();
        return;
    }

    if let Some(t) = args::get_arg(&args, "--threads") {
        if let Ok(n) = t.parse::<usize>() {
            helium_kernels::set_num_threads(n);
        }
    }
    if args[1] != "moe" {
        args::configure_backend(&args);
    }

    let cmd = args[1].as_str();
    let res: Result<(), String> = match cmd {
        "tokenize" => cmd_data::cmd_tokenize(&args[2..]),
        "prepare" => cmd_data::cmd_prepare(&args[2..]),
        "pack-cpt" => cmd_data::cmd_pack_cpt(&args[2..]),
        "init" => cmd_train::cmd_init(&args[2..]),
        "train" => cmd_train::cmd_train(&args[2..]),
        "cook" => cmd_train::cmd_cook(&args[2..]),
        "cpt" => cmd_train::cmd_cpt(&args[2..]),
        "sft" => cmd_train::cmd_sft(&args[2..]),
        "lora" => cmd_train::cmd_lora(&args[2..]),
        "merge-lora" => cmd_train::cmd_merge_lora(&args[2..]),
        "grpo" => cmd_train::cmd_grpo(&args[2..]),
        "grpo-agent" => cmd_train::cmd_grpo_agent(&args[2..]),
        "dpo" => cmd_train::cmd_dpo(&args[2..]),
        "rag" => cmd_data::cmd_rag(&args[2..]),
        "export-hf" => cmd_infer::cmd_export_hf(&args[2..]),
        "export-gguf" => cmd_infer::cmd_export_gguf(&args[2..]),
        "serve" => cmd_infer::cmd_serve(&args[2..]),
        "generate" => cmd_infer::cmd_generate(&args[2..]),
        "agent" => cmd_infer::cmd_agent(&args[2..]),
        "chat" => cmd_infer::cmd_chat(&args[2..]),
        "inspect" => cmd_infer::cmd_inspect(&args[2..]),
        "eval" => cmd_infer::cmd_eval(&args[2..]),
        "eval-base" => cmd_infer::cmd_eval_base(&args[2..]),
        "fetch-bench" => cmd_data::cmd_fetch_bench(&args[2..]),
        "fetch-data" => cmd_data::cmd_fetch_data(&args[2..]),
        "pull" => cmd_data::cmd_pull(&args[2..]),
        "cuda-selftest" => cmd_infer::cmd_cuda_selftest(&args[2..]),
        "cuda-attn-bench" => cmd_infer::cmd_cuda_attn_bench(&args[2..]),
        "preflight" => cmd_train::cmd_preflight(&args[2..]),
        "bench" => cmd_infer::cmd_bench(&args[2..]),
        "moe" => moe::cmd_moe(&args[2..]),
        "help" | "--help" | "-h" => {
            args::print_usage();
            Ok(())
        }
        other => Err(format!("Unknown subcommand '{other}'. Run `helium --help`.")),
    };

    if let Err(e) = res {
        eprintln!("Error: {e}");
        std::process::exit(1);
    }
}
