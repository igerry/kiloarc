"""Run the full W4A16 text model with project GPU kernels and host-resident PLE."""
import argparse
import ctypes
from contextlib import ExitStack
import json
import os
from pathlib import Path
import re
import sys
import time

# Expandable segments keep long prefill from fragmenting device memory: with the default allocator a 256K prompt
# held 8 GiB more than it used and the driver spilled the excess to system memory. Set before torch allocates.
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

import torch

import qwen4_kv
from qwen4_slice import Checkpoint, PackedExperts, PROMPT, load_backbone
from qwen4_xpu import PackedRoutedExperts, packed_launcher

# Repository root, found through symlinks so copies of this module elsewhere still point here.
ROOT = Path(__file__).resolve().parent.parent
# An installed wheel carries the B70 library beside the modules; a source tree builds it with make.
PACKAGED_KERNEL = Path(__file__).resolve().with_name("libkiloarc.so")
DEFAULT_KERNEL = PACKAGED_KERNEL if PACKAGED_KERNEL.is_file() else ROOT / "build" / "b70" / "libkiloarc.so"
HF_MODEL = re.compile(r"[A-Za-z0-9][\w.-]*/[\w.-]+")


def user_cache():
    """Directory for the installed package's converted weights."""
    return Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "kiloarc"


def resolve_checkpoint(parser, checkpoint):
    """A local directory as given, or a Hugging Face model name downloaded on first use."""
    if checkpoint.exists() or not HF_MODEL.fullmatch(str(checkpoint)):
        return checkpoint
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import HfHubHTTPError, RepositoryNotFoundError
    print(f"KiloArc: {checkpoint} is not a local directory; downloading it from Hugging Face "
          "(the first time takes a while)", file=sys.stderr, flush=True)
    try:
        return Path(snapshot_download(str(checkpoint)))
    except RepositoryNotFoundError:
        parser.error(f"{checkpoint} is neither a local directory nor a Hugging Face model")
    except (HfHubHTTPError, OSError) as error:
        parser.error(f"could not download {checkpoint}: {error}")


def compare_output_heads(hidden, source, kernel, directory, current_head):
    from qwen4_dense_w8 import DenseLoader, W8Linear
    from qwen4_static import project_head

    heads = {}
    if torch.is_tensor(current_head):
        heads["bf16"] = current_head
        launch = W8Linear.bind(ctypes.CDLL(str(kernel.resolve())))
        heads["w8"] = DenseLoader(source, hidden.device, launch, directory)("lm_head.weight")
    else:
        heads["bf16"] = source.tensor("lm_head.weight").to(hidden.device)
        heads["w8"] = current_head
    scores = {}
    candidates = set()
    for name, head in heads.items():
        raw = project_head(hidden, head)
        logits = raw.flatten().float().cpu()
        # Stable ordering agrees with argmax on tied BF16 logits.
        ids = logits.argsort(descending=True, stable=True)[:5]
        scores[name] = [{"id": int(i), "logit": float(logits[i])} for i in ids]
        candidates.update(ids.tolist())
        if name == "w8" and raw.dtype == torch.float32:
            rounded = logits.bfloat16().float()
            ids = rounded.argsort(descending=True, stable=True)[:5]
            scores["w8_rounded_bf16"] = [{"id": int(i), "logit": float(rounded[i])} for i in ids]
            candidates.update(ids.tolist())
    # A few checkpoint rows suffice to separate weight error from the final
    # BF16 store. This list ranks only the candidates exposed by the two heads.
    ids = sorted(candidates)
    rows = source.tensor("lm_head.weight")[ids].double()
    dots = rows @ hidden.flatten().cpu().double()
    scores["checkpoint_candidate_dots"] = [{"id": ids[i], "logit": float(dots[i])}
                                          for i in dots.argsort(descending=True, stable=True).tolist()]
    return scores


def decode(model, head, device, count, prompt_ids):
    from qwen4_static import project_head
    if device.type == "xpu":
        torch.xpu.synchronize()
    t0 = time.perf_counter()
    prompt = torch.tensor([prompt_ids], device=device)
    result = model(input_ids=prompt, use_cache=True)
    token = project_head(result.last_hidden_state[:, -1], head).argmax(-1)
    generated = [int(token)]
    prefill = time.perf_counter() - t0
    start = time.perf_counter()
    for _ in range(count - 1):
        result = model(input_ids=token.view(1, 1), cache=result.cache, use_cache=True)
        token = project_head(result.last_hidden_state[:, -1], head).argmax(-1)
        generated.append(int(token))
    elapsed = time.perf_counter() - start
    return dict(prompt=prompt_ids, ids=generated, prefill_s=prefill, decode_steps=count - 1,
                decode_seconds=elapsed, decode_tokens_s=(count - 1) / elapsed, mtp=False)


def expert_label(model):
    """Routed expert format for the output record."""
    reader = getattr(model.layers[0].mlp.experts, "reader", None)
    layout = reader.layout if reader is not None else "int4"
    return {"int4": "W4A16", "gptq": "GPTQ INT4", "mxfp4": "MXFP4", "nvfp4": "NVFP4",
            "fp8": "W4A16 (from FP8)", "bf16": "W4A16 (from BF16)", "fused": "W4A16 (from BF16)"}[layout]


def ple_label(model):
    table = next(layer.ple.ple_embedding.ngram_embedding for layer in model.layers if layer.ple is not None)
    return "host " + {0: "FP8", 1: "BF16", 2: "MXFP8"}.get(getattr(table, "format", 0), "FP8")

def main(argv=None, *, evaluate_quality=None, runtime_eval=False):
    parser = argparse.ArgumentParser(prog="kiloarc", description="KiloArc: Qwen4-35B-A3B inference on an Intel Arc Pro B70")
    parser.add_argument("checkpoint", type=Path,
                        help="Qwen4-35B-A3B checkpoint directory (BF16, FP8, NVFP4, MXFP4, GPTQ INT4 or W4A16), "
                             "or its Hugging Face name, downloaded on first use")
    parser.add_argument("kernel", type=Path, nargs="?",
                        help="kernel library (default: the one installed with the package, or build/b70/libkiloarc.so)")
    parser.add_argument("--device", choices=("cpu", "xpu"), default="xpu")
    parser.add_argument("--compare", type=Path, help="previous output JSON from the same W4 checkpoint")
    parser.add_argument("--tokens", "--max-new-tokens", type=int)
    parser.add_argument("--repetitions", type=int, default=5, help="complete requests per timing series")
    parser.add_argument("--gpu-access", choices=("unreserved", "exclusive"), default="unreserved",
                        help="declare exclusive only when the operator has reserved this GPU for the run")
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--prompt-ids", nargs="+", type=int, default=PROMPT, help="unpadded tokenized input")
    inputs.add_argument("--pp512", action="store_true", help="use fixed 512-token measured and warm-up prompts")
    inputs.add_argument("--prefill-length", type=int, choices=(64, 128, 256, 512, 1024),
                        help="use fixed measured and warm-up prompts for the length scan")
    inputs.add_argument("--text", "--prompt", help="generate text from a prompt")
    inputs.add_argument("--interactive", action="store_true", help="retain the cache across chat turns on stdin")
    inputs.add_argument("--serve", nargs="?", const="127.0.0.1:8080", metavar="HOST:PORT",
                        help="serve concurrent text requests over HTTP")
    parser.add_argument("--batch-decode", action=argparse.BooleanOptionalAction,
                        help="decode concurrent HTTP requests together (default: on; never changes their output)")
    parser.add_argument("--warmup", action=argparse.BooleanOptionalAction,
                        help="warm the HTTP inference paths before announcing the listening address")
    parser.add_argument("--served-model-name", default="Qwen4-35B-A3B",
                        help="model ID reported by /v1/models and expected in requests (default: Qwen4-35B-A3B)")
    parser.add_argument("--api-key", help="require this key as 'Authorization: Bearer <key>' on HTTP requests")
    parser.add_argument("--max-num-seqs", type=int, default=4, metavar="N",
                        help="HTTP requests processed at once; later requests wait in a queue (default: 4)")
    parser.add_argument("--reasoning-effort", choices=("off", "low", "high", "xhigh"), default="off",
                        help="default thinking for chat requests that do not set reasoning_effort (default: off)")
    parser.add_argument("--mtp", type=int, nargs="?", const=3, default=None, metavar="N",
                        help="speculative greedy decoding with the checkpoint MTP layer, "
                             "proposing N tokens per step (1 to 3; default 3)")
    parser.add_argument("--chat", action="store_true", help="apply the checkpoint chat template to --text")
    parser.add_argument("--image", type=Path, action="append", default=[], help="image file included in the first user message")
    parser.add_argument("--stream", action="store_true", help="write completed text fragments as they arrive")
    parser.add_argument("--temperature", type=float, default=0, help="sampling temperature; zero selects greedy")
    parser.add_argument("--top-k", type=int, default=0, help="keep this many candidates when sampling (zero: all)")
    parser.add_argument("--top-p", type=float, default=1, help="keep the smallest prefix reaching this probability")
    parser.add_argument("--seed", type=int, help="seed for reproducible sampling")
    parser.add_argument("--stop", action="append", default=[], help="stop before the given text (repeatable)")
    parser.add_argument("--ignore-eos", action="store_true", help="generate past the checkpoint end tokens")
    parser.add_argument("--json", action="store_true", help="report the text, tokens and timing as JSON")
    parser.add_argument("--fused-pointwise", action="store_true", help="use fused BF16 operations in fixed-buffer decode")
    parser.add_argument("--long-qsa", action="store_true", help="explicitly use dense-causal QSA for long prefill")
    parser.add_argument("--long-prompt-graph", action="store_true", help="experimental exact-length QSA graph")
    parser.add_argument("--prompt-graph", action="store_true", help="capture a fresh-state graph for the prompt length")
    parser.add_argument("--dense-w8-dir", type=Path, help="store and reuse native INT8 dense weights in this directory")
    parser.add_argument("--dense-w8-scope", choices=("all", "delta-head", "head", "hc-up-head", "hc-both-head"), default="all",
                        help="select the dense matrices used as W8, including the output head")
    parser.add_argument("--w8-scale-search", action="store_true",
                        help="minimize group weight reconstruction error at pack time (use a separate cache)")
    parser.add_argument("--hc-down-group", type=int, choices=(32,128), default=128,
                        help="weight scale group size for W8 residual down projections")
    parser.add_argument("--delta-w8-g32", choices=("all", "out"),
                        help="add group-32 W8 DeltaNet projections to a residual W8 configuration")
    qsa_precision = parser.add_mutually_exclusive_group()
    qsa_precision.add_argument("--qsa-w8-g32", action="store_true",
                        help="use group-32 W8 QSA query, key, value and output projections")
    qsa_precision.add_argument("--qsa-out-w8-g32", action="store_true",
                        help="quantize only the QSA output projection, keeping Q/K/V in BF16")
    parser.add_argument("--shared-w8-g32", action="store_true",
                        help="use group-32 W8 shared expert projections with the original BF16 router")
    parser.add_argument("--router-w8-g32", action="store_true",
                        help="use a group-32 W8 projection to score the 256 routed experts")
    parser.add_argument("--hc-up-head-g32", action="store_true",
                        help="use group-32 W8 for layer HC up projections and the output head")
    parser.add_argument("--fused-route", action="store_true",
                        help="combine shared expert activation, router softmax and expert selection")
    parser.add_argument("--shared-fixed-stride", action="store_true",
                        help="read merged router and shared expert BF16 matrices from fixed-stride tiles in decode")
    parser.add_argument("--qsa-merged-bf16", action="store_true",
                        help="submit lossless BF16 Q/K/V in one cached-step XMX launch")
    parser.add_argument("--context", type=int, default=2048, help="maximum tokens per request, prompt plus output (default 2048; the startup log shows what fits in GPU memory)")
    parser.add_argument("--kv-cache-dtype", choices=qwen4_kv.CHOICES, default="auto",
                        help="attention K/V cache format: auto (BF16), bfloat16, fp8 (E4M3, one scale per vector), "
                             "fp8_e4m3 (same as fp8) or nvfp4 (E2M1, one E4M3 scale per 16 values; the format "
                             "Qwen4 was trained for); default: auto")
    # Attention above 128 slots always decodes with the native QSA kernels; the flag is accepted so that
    # older command lines still run, and changes nothing.
    parser.add_argument("--native-qsa", action="store_true", help="always on")
    parser.add_argument("--native-prompt-qsa", action="store_true",
                        help="try the direct indexed XMX attention for long prompts")
    index_mode = parser.add_mutually_exclusive_group()
    index_mode.add_argument("--native-prompt-index",action="store_true",
                            help="try batched XMX index scoring and stable selection for long prompts")
    index_mode.add_argument("--native-prompt-rank",action="store_true",
                            help="keep Torch FP32 scoring and use native stable selection for long prompts")
    parser.add_argument("--short-attention", action="store_true",
                        help="fuse cached attention weighting and gating for up to 128 reachable keys")
    parser.add_argument("--probe-heads", type=Path, metavar="W8_DIR",
                        help="compare BF16 and W8 head logits on the final cached step after timing")
    parser.add_argument("--fp32-logits", action="store_true",
                        help="retain FP32 W8 vocabulary scores through greedy token selection")
    parser.add_argument("--trace-layers", type=Path, metavar="NPZ",
                        help="save final cached step layer outputs and routing decisions after timing")
    parser.add_argument("--profile-stages", action="store_true",
                        help="after timing, replay operation families using the next cached token's inputs")
    parser.add_argument("--sample-logits", nargs="+", type=int, default=[], metavar="STEP",
                        help="report the top two logits after timing at one-based cached output positions")
    parser.add_argument("--dense-w8", action="store_true", help="store dense projections as group-128 INT8 with BF16 activations")
    parser.add_argument("--w8-head-dir", type=Path, metavar="W8_DIR",
                        help="load only the output head as W8A16 and retain the BF16 backbone")
    parser.add_argument("--block-delta", action="store_true", help="use lossless block BF16 for DeltaNet decode projections")
    parser.add_argument("--reverse-delta-merge", action="store_true",
                        help="change only the FP32 partial-sum order in block BF16 DeltaNet projections")
    parser.add_argument("--delta-fixed-stride", action="store_true",
                        help="use fixed-address tiles for lossless BF16 DeltaNet decode projections")
    parser.add_argument("--qsa-fixed-stride", action="store_true",
                        help="use fixed-address BF16 tiles for QSA query and output decode projections")
    parser.add_argument("--fused-hc-up", action="store_true",
                        help="fuse the single-token BF16 four-stream up projection and mixture")
    parser.add_argument("--screen-w8-head", action="store_true", help="screen group-32 W8 head tiles by high-nibble bounds")
    parser.add_argument("--screen-head", action="store_true", help="bound the greedy output before reading dense head rows")
    parser.add_argument("--xmx-experts", action="store_true", help="use BF16 XMX for W4A16 gate/up projections")
    parser.add_argument("--count-routes", action="store_true", help="bucket long-prompt slots by expert on the GPU")
    parser.add_argument("--expert-rows", type=int, choices=(8,16), default=8)
    parser.add_argument("--dense-rows", type=int, choices=(8,16), default=8)
    parser.add_argument("--direct-expert-input", action="store_true",
                        help="read BF16 inputs directly in the row-major W4A16 gate/up kernel")
    parser.add_argument("--expert-bf16-intermediate", action="store_true",
                        help="store the routed SwiGLU activation in BF16 before its W4 down projection")
    parser.add_argument("--w4a8-experts", action="store_true", help="use dynamic INT8 activations in routed experts")
    parser.add_argument("--tiled", action="store_true", help="interleave 16 expert output rows on XPU")
    parser.add_argument("--schedule", choices=("eager", "static", "graph"), default="eager")
    parser.add_argument("--fused-delta", action="store_true", help="use the Xe2 single-token DeltaNet kernel")
    parser.add_argument("--long-prefill", action="store_true",
                        help="fresh prompt DeltaNet rows and convolution, counted expert routes, 16-row dense W8")
    parser.add_argument("--parallel-prompt-ple", action="store_true", help="expand host FP8 rows across four CPU workers")
    ple_options = parser.add_mutually_exclusive_group()
    ple_options.add_argument("--prefault-ple", action="store_true",
                             help="populate host PLE page tables before serving")
    ple_options.add_argument("--background-prefault-ple", action="store_true",
                             help="prefault resident PLE pages during model loading")
    parser.add_argument("--deterministic-onednn", action=argparse.BooleanOptionalAction,
                        help="override oneDNN determinism for the entire command")
    parser.add_argument("--profile-prompt-ple", action="store_true", help="record host PLE lookup duration and process faults")
    parser.add_argument("--fp32-routing", action=argparse.BooleanOptionalAction, default=None,
                        help="override fidelity routing precision (FP32 by default with a current library)")
    parser.add_argument("--preset", choices=("fidelity", "speed"),
                        help="measured B70 configuration (default: speed for ordinary XPU requests)")
    public = {"checkpoint", "kernel", "help", "dense_w8_dir", "context", "kv_cache_dtype", "max_num_seqs",
              "text", "chat", "image",
              "interactive", "serve", "tokens", "stream", "temperature", "top_k", "top_p", "seed", "stop",
              "ignore_eos", "json", "mtp", "warmup", "batch_decode", "prompt_ids", "repetitions", "served_model_name",
              "api_key", "reasoning_effort"}
    for action in parser._actions:
        # Development switches stay accepted but are left out of --help.
        if action.dest not in public:
            action.help = argparse.SUPPRESS
    argv = sys.argv[1:] if argv is None else argv
    # "--mtp" alone or "--mtp N": never take a following positional argument as N.
    argv = [*argv]
    for i, arg in enumerate(argv):
        if arg == "--mtp":
            following = argv[i+1] if i+1 < len(argv) else ""
            if following.isdigit():
                argv[i:i+2] = [f"--mtp={following}", ""]
            else:
                argv[i] = "--mtp=3"
    argv = [arg for arg in argv if arg != ""]
    args = parser.parse_args(argv)
    if args.mtp is not None and not 1 <= args.mtp <= 3:
        parser.error("--mtp takes 1 to 3 draft tokens per step")
    args.checkpoint = resolve_checkpoint(parser, args.checkpoint)
    if args.kernel is None and args.device == "xpu":
        if not DEFAULT_KERNEL.is_file():
            parser.error(f"no kernel library at {DEFAULT_KERNEL}; run make, or pass the library path")
        args.kernel = DEFAULT_KERNEL
    text_mode = args.text is not None or args.interactive or args.serve is not None
    if args.mtp and not text_mode:
        parser.error("--mtp requires a text or HTTP request")
    if args.serve is None and (args.batch_decode is not None or args.warmup is not None):
        parser.error("--batch-decode and --warmup require --serve")
    given = {option.split("=",1)[0] for option in argv if option.startswith("--")}
    if args.serve is None and given & {"--served-model-name", "--api-key", "--reasoning-effort", "--max-num-seqs"}:
        parser.error("--served-model-name, --api-key, --reasoning-effort and --max-num-seqs require --serve")
    if args.max_num_seqs < 1:
        parser.error("--max-num-seqs must be at least 1")
    explicit_tokens = args.tokens is not None
    if args.tokens is None:
        args.tokens = 128 if text_mode else 4
    text_options = ("--chat", "--image", "--stream", "--temperature", "--top-k", "--top-p",
                    "--seed", "--stop", "--ignore-eos", "--json", "--context", "--served-model-name",
                    "--api-key", "--reasoning-effort")
    if not text_mode and any(option.split("=",1)[0] in text_options for option in argv):
        parser.error("text options require --text, --interactive or --serve")
    if text_mode:
        from qwen4_runtime import Sampling
        try:
            sampling = Sampling(args.temperature, args.top_k, args.top_p, args.seed)
            if any(not word for word in args.stop):
                raise ValueError("stop strings must be nonempty")
        except ValueError as error:
            parser.error(str(error))
        if args.image and args.serve is not None:
            parser.error("pass images in each HTTP request rather than using --image with --serve")
        if args.json and (args.stream or args.interactive or args.serve is not None):
            parser.error("--json is available for a single, non-streaming text request")
    request_options = {"--device", "--preset", "--dense-w8-dir", "--tokens", "--repetitions", "--gpu-access",
                       "--long-qsa", "--long-prompt-graph", "--native-qsa", "--native-prompt-qsa", "--native-prompt-index", "--native-prompt-rank", "--prompt-ids", "--pp512", "--prefill-length", "--compare", "--profile-stages",
                       "--fp32-routing", "--no-fp32-routing", "--profile-prompt-ple", "--prefault-ple", "--background-prefault-ple", "--deterministic-onednn", "--no-deterministic-onednn", "--sample-logits", "--trace-layers", "--max-new-tokens", "--text", "--prompt", "--interactive", "--serve", "--batch-decode", "--no-batch-decode", "--warmup", "--no-warmup", "--mtp", "--kv-cache-dtype", "--max-num-seqs", *text_options}
    kernel_options = [arg.split("=",1)[0] for arg in argv if arg.startswith("--")
                      and arg.split("=",1)[0] not in request_options]
    if not args.preset and not kernel_options and args.device == "xpu" and args.kernel and evaluate_quality is None:
        args.preset = "speed"
    if args.preset:
        if not args.kernel or args.device != "xpu":
            parser.error("--preset requires the XPU kernel library")
        if kernel_options:
            parser.error(f"--preset selects its own kernel options; remove {kernel_options[0]}")
        if args.dense_w8_dir is None:
            args.dense_w8_dir = ((user_cache() if args.kernel.resolve() == PACKAGED_KERNEL else args.kernel.parent)
                                 / "dense-w8a16-g128")
        args.schedule = "graph"
        common = ("fused_delta", "fused_pointwise", "prompt_graph", "fused_hc_up", "xmx_experts",
                  "short_attention", "fused_route", "hc_up_head_g32", "expert_bf16_intermediate",
                  "fp32_logits", "screen_w8_head", "long_prefill", "parallel_prompt_ple")
        if args.preset == "fidelity":
            args.dense_w8_scope = "head"
            switches = ("block_delta", "qsa_merged_bf16", "shared_fixed_stride")
        else:
            args.dense_w8_scope = "hc-both-head"
            args.hc_down_group = 32
            args.delta_w8_g32 = "all"
            switches = ("qsa_w8_g32", "router_w8_g32", "shared_w8_g32")
        for key in common + switches:
            setattr(args, key, True)
    if (text_mode and args.preset == "speed"
            and not given & {"--native-prompt-qsa", "--native-prompt-index", "--native-prompt-rank"}):
        # Long prompts use the native indexed attention and stable selection by default.
        args.native_prompt_qsa = args.native_prompt_rank = True
    if args.fp32_routing and args.preset != "fidelity":
        parser.error("--fp32-routing requires the fidelity preset")
    if args.mtp and args.preset!="speed":
        parser.error("--mtp requires the speed preset")
    prompt_fusions = args.long_qsa or args.long_prompt_graph
    use_runtime_prompt = evaluate_quality is None or runtime_eval
    if prompt_fusions and not args.preset:
        parser.error("dense-causal long prompts require a B70 preset")
    if (args.prefault_ple or args.background_prefault_ple) and not args.parallel_prompt_ple:
        parser.error("PLE prefaulting requires --parallel-prompt-ple or a B70 preset")
    if args.parallel_prompt_ple and (not args.kernel or args.device != "xpu"):
        parser.error("--parallel-prompt-ple requires the B70 XPU runner and kernel library")
    if args.long_prefill:
        if not (args.fused_delta and args.fused_pointwise):
            parser.error("--long-prefill requires --fused-delta and --fused-pointwise")
        args.count_routes = True
        args.dense_rows = 16
    warm_ids = None
    if args.pp512 or args.prefill_length:
        from qwen4_timing import pp512_prompts
        args.prompt_ids, warm_ids = pp512_prompts(args.prefill_length or 512)
    if args.reverse_delta_merge and (not args.block_delta or args.delta_fixed_stride):
        parser.error("--reverse-delta-merge requires --block-delta with the regular packed layout")
    if args.repetitions < 1:
        parser.error("--repetitions must be positive")
    args.dense_w8 = args.dense_w8 or args.dense_w8_dir is not None
    if args.sample_logits and (args.schedule == "eager" or any(s < 2 or s > args.tokens for s in args.sample_logits)):
        parser.error("--sample-logits requires static or graph scheduling and output positions 2 through --tokens")
    if args.fp32_logits and not (args.dense_w8 or args.w8_head_dir):
        parser.error("--fp32-logits requires a W8 output head")
    if args.shared_fixed_stride and (not args.fused_pointwise or args.shared_w8_g32 or
                                     (args.dense_w8 and args.dense_w8_scope == "all")):
        parser.error("--shared-fixed-stride requires --fused-pointwise and BF16 shared expert weights")
    if args.fused_route and not args.fused_pointwise:
        parser.error("--fused-route requires --fused-pointwise")
    if args.shared_w8_g32 and args.dense_w8_scope not in ("head", "hc-up-head", "hc-both-head"):
        parser.error("--shared-w8-g32 requires a head or residual W8 scope")
    if args.hc_up_head_g32 and args.dense_w8_scope not in ("head", "hc-up-head", "hc-both-head"):
        parser.error("--hc-up-head-g32 requires a scope with a selectable group-32 head")
    if args.router_w8_g32 and not args.dense_w8:
        parser.error("--router-w8-g32 requires dense W8 loading")
    if args.router_w8_g32 and args.shared_fixed_stride:
        parser.error("the fixed shared/router projection requires BF16 router weights")
    args.qsa_fixed_stride = args.qsa_fixed_stride or args.qsa_merged_bf16
    if args.short_attention and not args.fused_pointwise:
        parser.error("--short-attention requires --fused-pointwise")
    qsa_w8 = args.qsa_w8_g32 or args.qsa_out_w8_g32
    if qsa_w8 and args.dense_w8_scope not in ("head", "hc-up-head", "hc-both-head"):
        parser.error("group-32 QSA weights require a head or residual W8 scope")
    if args.qsa_w8_g32 and args.qsa_fixed_stride:
        parser.error("BF16 Q/K/V packing requires BF16 Q/K/V weights")
    if args.delta_w8_g32 and args.dense_w8_scope not in ("head", "hc-up-head", "hc-both-head"):
        parser.error("--delta-w8-g32 requires a head or residual W8 scope")
    if args.hc_down_group == 32 and args.dense_w8_scope != "hc-both-head":
        parser.error("--hc-down-group 32 requires --dense-w8-scope hc-both-head")
    args.block_delta = args.block_delta or args.delta_fixed_stride
    if args.direct_expert_input and (not args.fused_pointwise or args.tiled or args.w4a8_experts or args.xmx_experts):
        parser.error("--direct-expert-input requires fused pointwise and row-major W4A16 experts")
    if args.expert_bf16_intermediate and not ((args.direct_expert_input or args.xmx_experts) and args.device == "xpu"):
        parser.error("--expert-bf16-intermediate requires XPU and a direct or XMX expert kernel")
    if args.qsa_fixed_stride and (not args.fused_pointwise or (args.dense_w8 and args.dense_w8_scope == "all")):
        parser.error("--qsa-fixed-stride requires --fused-pointwise and BF16 QSA matrices")
    if args.fused_hc_up and not args.fused_pointwise:
        parser.error("--fused-hc-up requires --fused-pointwise")
    if args.dense_w8_scope != "all" and not args.dense_w8:
        parser.error("--dense-w8-scope requires --dense-w8 or --dense-w8-dir")
    if args.w8_scale_search and not args.dense_w8:
        parser.error("--w8-scale-search requires --dense-w8 or --dense-w8-dir")
    if args.trace_layers and not args.fused_pointwise:
        parser.error("--trace-layers requires --fused-pointwise")
    if args.w8_head_dir and (args.dense_w8 or args.device != "xpu" or not args.kernel or args.screen_head):
        parser.error("--w8-head-dir requires the BF16 backbone, an XPU kernel library, and direct head projection")
    if args.probe_heads and (args.schedule == "eager" or not args.kernel):
        parser.error("--probe-heads requires a fixed-buffer XPU schedule and a kernel library")
    if args.probe_heads and args.dense_w8_dir and args.probe_heads.resolve() != args.dense_w8_dir.resolve():
        parser.error("use the same W8 directory for the run and head comparison")
    if args.tokens < (1 if text_mode else 2):
        parser.error("choose at least two output tokens for cached decoding")
    delta_w8 = args.dense_w8 and (args.dense_w8_scope in ("all", "delta-head") or args.delta_w8_g32 == "all")
    if args.profile_stages and not (args.fused_pointwise and args.fused_delta and (args.block_delta or delta_w8)
                                    and (args.dense_w8 or args.w8_head_dir)):
        parser.error("--profile-stages requires fused pointwise and DeltaNet, packed DeltaNet projections and a W8 head")
    if args.dense_w8 and (args.device != "xpu" or args.screen_head or args.w4a8_experts or
                          (delta_w8 and args.block_delta)):
        parser.error("dense W8 requires XPU, direct W8 head, W4A16 routed experts and one layout per projection")
    if args.xmx_experts and (args.device != "xpu" or args.tiled or args.w4a8_experts):
        parser.error("--xmx-experts requires XPU with W4A16 and the original down layout")
    if args.w4a8_experts and (args.device != "xpu" or args.tiled):
        parser.error("--w4a8-experts requires XPU and supplies its own weight layout")
    if args.prompt_graph and not (args.schedule == "graph" and args.fused_pointwise and args.fused_delta):
        parser.error("--prompt-graph requires --schedule graph --fused-pointwise --fused-delta")
    if args.block_delta and not (args.fused_delta and args.device == "xpu"):
        parser.error("--block-delta requires XPU and --fused-delta")
    if args.screen_w8_head and not (args.dense_w8 and args.hc_up_head_g32 and args.fp32_logits
                                    and args.prompt_graph and args.kernel and args.schedule == "graph"):
        parser.error("--screen-w8-head requires a group-32 W8 FP32 head and prompt/decode graphs")
    if args.screen_head and not (args.prompt_graph and args.kernel):
        parser.error("--screen-head requires --prompt-graph and a kernel library")
    if args.fused_pointwise and args.schedule == "eager":
        parser.error("--fused-pointwise requires a fixed-buffer schedule")
    if (args.native_qsa or args.native_prompt_qsa or args.native_prompt_index or args.native_prompt_rank) and not args.fused_pointwise:
        parser.error("native QSA options require native pointwise kernels")
    if args.schedule != "eager" and args.device != "xpu":
        parser.error("the fixed-buffer schedule requires XPU")
    if args.fused_delta and args.device != "xpu":
        parser.error("--fused-delta requires XPU")
    if args.count_routes and not (args.xmx_experts and args.expert_bf16_intermediate):
        parser.error("--count-routes requires BF16-intermediate XMX experts")
    if args.expert_rows == 16 and not args.count_routes:
        parser.error("--expert-rows 16 requires --count-routes")
    if args.dense_rows == 16 and not args.dense_w8:
        parser.error("--dense-rows 16 requires dense W8")
    torch.set_num_threads(4)
    device = torch.device(args.device)
    if text_mode and (device.type != "xpu" or not args.preset):
        parser.error("the text runtime requires the XPU kernel library and the default B70 configuration")
    if args.kv_cache_dtype not in ("auto", "bfloat16"):
        if device.type != "xpu" or not args.preset:
            parser.error(f"--kv-cache-dtype {args.kv_cache_dtype} requires the XPU kernel library and the default B70 configuration")
        try:
            qwen4_kv.configure(ctypes.CDLL(str(args.kernel.resolve())), args.kv_cache_dtype)
        except ValueError as error:
            parser.error(str(error))
    name = args.device
    experts = PackedExperts
    if device.type == "xpu":
        if args.kernel is None:
            parser.error("the XPU path requires a kernel library")
        launch = packed_launcher(args.kernel, args.tiled)
        name = torch.xpu.get_device_name(device)
        if args.w4a8_experts:
            from qwen4_w4a8 import W4A8Experts
            library = ctypes.CDLL(str(args.kernel.resolve()))
            def experts(source, prefix):
                return W4A8Experts(source, prefix, device, library)
        else:
            gate = ctypes.CDLL(str(args.kernel.resolve())) if args.xmx_experts else None
            direct = None
            if args.direct_expert_input:
                library = ctypes.CDLL(str(args.kernel.resolve()))
                direct = (library.qwen4_w4_bf16_intermediate if args.expert_bf16_intermediate
                          else library.qwen4_w4_shared_bf16)
                direct.argtypes = [ctypes.c_void_p] * 15 + [ctypes.c_size_t] * 4 + [ctypes.c_char_p, ctypes.c_size_t]
                direct.restype = ctypes.c_int
            def experts(source, prefix):
                return PackedRoutedExperts(source, prefix, device, launch, args.tiled, gate, direct,
                                           args.expert_bf16_intermediate, args.count_routes, args.expert_rows)
    with torch.inference_mode(), ExitStack() as stack:
        if args.deterministic_onednn is not None:
            stack.callback(setattr, torch.backends.mkldnn, "deterministic", torch.backends.mkldnn.deterministic)
            torch.backends.mkldnn.deterministic = args.deterministic_onednn
        startup = time.perf_counter()
        src = Checkpoint(args.checkpoint, stack)
        background_ple = mappings = None
        if args.background_prefault_ple:
            from qwen4_prompt_ple import prefetch_resident_ple
            background_ple,mappings = prefetch_resident_ple(src,stack)
        loader = w8 = None
        if args.dense_w8 or args.w8_head_dir:
            from qwen4_dense_w8 import W8Linear, DenseLoader
            library = ctypes.CDLL(str(args.kernel.resolve()))
            w8 = W8Linear.bind(library)
            group32 = None
            if (args.hc_down_group == 32 or args.delta_w8_g32 or qsa_w8 or args.shared_w8_g32
                    or args.router_w8_g32 or args.hc_up_head_g32):
                group32 = W8Linear.bind(library, hc_g32=True, prefill_rows=args.dense_rows)
            loader = DenseLoader(src, device, w8, args.dense_w8_dir or args.w8_head_dir,
                                 args.dense_w8_scope, args.w8_scale_search,
                                 group32 if args.hc_down_group == 32 else None,
                                 group32 if args.delta_w8_g32 else None, args.delta_w8_g32,
                                 group32 if qsa_w8 else None,
                                 group32 if args.shared_w8_g32 else None,
                                 qsa_output_only=args.qsa_out_w8_g32,
                                 router_g32=group32 if args.router_w8_g32 else None,
                                 up_head_g32=group32 if args.hc_up_head_g32 else None)
        model = load_backbone(src, 40, device, torch.bfloat16, experts, loader if args.dense_w8 else None)
        model_load_s = time.perf_counter() - startup
        if any(token < 0 or token >= model.config.vocab_size for token in args.prompt_ids):
            parser.error("prompt ID outside the checkpoint vocabulary")
        ple_samples = []
        if args.parallel_prompt_ple or args.profile_prompt_ple:
            from qwen4_prompt_ple import configure
            lib = ctypes.CDLL(str(args.kernel.resolve())) if args.parallel_prompt_ple else None
            ple_samples = configure(model,lib,args.parallel_prompt_ple,args.profile_prompt_ple,stack)
        ple_pages = None
        if args.prefault_ple:
            from qwen4_prompt_ple import prefault_ple
            table = model.layers[1].ple.ple_embedding.ngram_embedding
            ple_pages = prefault_ple([table.tables[i] for i in range(table.parts)],
                                     populate=True, check_residency=False)
        ops = None
        if args.fused_pointwise:
            from qwen4_pointwise import DecodeOps
            ops_library = ctypes.CDLL(str(args.kernel.resolve()))
            if args.preset and use_runtime_prompt and not prompt_fusions:
                prompt_abi = ("qwen4_prompt_route", "qwen4_prompt_delta_inputs", "qwen4_prompt_delta_norm")
                args.long_qsa = prompt_fusions = all(hasattr(ops_library,name) for name in prompt_abi)
            ops = DecodeOps(ops_library, args.qsa_fixed_stride, args.fused_hc_up,
                            args.hc_down_group if args.dense_w8_scope == "hc-both-head" else None, args.qsa_merged_bf16,
                            args.short_attention, args.fused_route, args.shared_fixed_stride, args.hc_up_head_g32,
                            prompt_fusions=prompt_fusions)
            if not hasattr(ops_library, "qwen4_weighted_qsa"):
                parser.error("the kernel library has no native QSA decoder (qwen4_weighted_qsa); rebuild it")
            # Ordinary speed requests use fused AV when available.
            # Speculation selects its validation weighting per request.
            ops.install_native_qsa("weighted")
            if (text_mode and args.preset=="speed" and hasattr(ops_library,"qwen4_av_qsa")
                    and hasattr(ops_library,"qwen4_qsa_scale_mask")):
                ops.install_dense_qsa()
            if args.native_prompt_qsa:
                ops.install_sparse_prompt()
            if args.native_prompt_index or args.native_prompt_rank:
                ops.install_prompt_index(torch_scores=args.native_prompt_rank)
        long_prompt_min = 17 if prompt_fusions and use_runtime_prompt else 64
        fp32_routing = False
        if args.preset == "fidelity":
            required = ("qwen4_bf16_router_fp32","qwen4_prompt_route_fp32",
                        "qwen4_route_and_activate_fp32","qwen4_fidelity_route_shared")
            available = all(hasattr(ops.library,name) for name in required)
            if args.fp32_routing and not available:
                parser.error("--fp32-routing requires a library with the native FP32 router ABI")
            fp32_routing = available and args.fp32_routing is not False
        if fp32_routing:
            from qwen4_route import install_fp32_router
            install_fp32_router(model,ops)
        elif prompt_fusions:
            from qwen4_dense_w8 import install_prompt_router
            install_prompt_router(model,ops.library,min_tokens=long_prompt_min)
        if args.fused_delta:
            from qwen4_delta import install_delta
            install_delta(model, ctypes.CDLL(str(args.kernel.resolve())), ops, args.block_delta,
                          w8 if delta_w8 else None, args.delta_fixed_stride, args.reverse_delta_merge, args.long_prefill,
                          prompt_min=long_prompt_min)
        head = (loader("lm_head.weight") if loader is not None
                else src.tensor("lm_head.weight").to(device=device, dtype=torch.bfloat16))
        if args.fp32_logits:
            head = head.fp32_head(library)
        if evaluate_quality is not None:
            return evaluate_quality(model, head, ops)
        screen_head = None
        if args.screen_head:
            from qwen4_screen_head import ScreenedHead
            screen_head = ScreenedHead(head, ctypes.CDLL(str(args.kernel.resolve())))
        if args.screen_w8_head:
            from qwen4_screen_head import ScreenedW8Head
            screen_head = ScreenedW8Head(head,library)
        if text_mode:
            from qwen4_runtime import TextEngine, run_cli
            try:
                engine = TextEngine(src, model, head, ops, screen_head,
                                    deterministic=args.deterministic_onednn is not False,context=args.context,
                                    mtp_kernel=args.kernel if args.mtp else None, mtp_drafts=args.mtp or 3,
                                    short_graphs=args.serve is not None and args.warmup is not False)
                if args.serve is None:
                    engine.report_context()
                else:
                    from qwen4_http import serve
                    # Requests that omit sampling fields get the checkpoint's generation
                    # defaults, unless the server was started with explicit values.
                    defaults = sampling if given & {"--temperature", "--top-k", "--top-p", "--seed"} else None
                    return serve(engine, args.serve, batch_decode=args.batch_decode is not False,
                                 warmup=args.warmup is not False, model_name=args.served_model_name,
                                 api_key=args.api_key, effort=args.reasoning_effort, defaults=defaults,
                                 max_tokens=args.tokens if explicit_tokens else None,
                                 max_num_seqs=args.max_num_seqs)
                return run_cli(engine, args, sampling)
            except ValueError as error:
                parser.error(str(error))
        deterministic_prefill = (args.deterministic_onednn is None and len(args.prompt_ids) >= long_prompt_min
                                 and (args.long_qsa or args.long_prompt_graph))
        ready_at_setup = background_ple.done() if background_ple else None
        startup_s = time.perf_counter() - startup
        if args.schedule == "eager":
            from qwen4_timing import summarize
            if warm_ids is None:
                warm_ids = list(reversed(PROMPT)) if args.prompt_ids != list(reversed(PROMPT)) else PROMPT
            decode(model, head, device, 2, warm_ids)
            requests = [decode(model, head, device, args.tokens, args.prompt_ids) for _ in range(args.repetitions)]
            result = dict(requests[0])
            if any(req["ids"] != result["ids"] for req in requests):
                raise ValueError("greedy IDs differ between repeated eager requests")
            samples = [dict(prefill_s=req["prefill_s"], prefill_tokens_s=len(req["prompt"])/req["prefill_s"],
                            decode_seconds=req["decode_seconds"], decode_tokens_s=req["decode_tokens_s"]) for req in requests]
            timing = summarize(samples)
            result.update({key: value["median"] for key,value in timing.items()})
            result.update(requests=samples, timing=timing, repetitions=args.repetitions, warmup_prompt=warm_ids)
        else:
            from qwen4_static import decode_static
            probe = None
            if args.probe_heads:
                def probe(hidden):
                    return compare_output_heads(hidden, src, args.kernel, args.probe_heads, head)
            trace = None
            if args.trace_layers:
                def trace(layers, history):
                    from qwen4_layer_trace import save_trace
                    save_trace(args.trace_layers, layers, history, src, ops)
            result = decode_static(model, head, device, args.tokens, args.schedule == "graph", ops, args.prompt_ids,
                                   args.prompt_graph, screen_head, probe, trace, args.profile_stages, args.sample_logits,
                                   args.repetitions, warm_ids, args.long_qsa, args.long_prompt_graph,
                                   deterministic_prefill=deterministic_prefill,long_prompt_min=long_prompt_min)
        record = dict(dense_format="W8A16 group128" if args.dense_w8 else "BF16", xmx_experts=args.xmx_experts, expert_format="W4A8" if args.w4a8_experts else expert_label(model), device=name, checkpoint=args.checkpoint.name, ple=ple_label(model), fused_delta=args.fused_delta,
                      schedule=args.schedule, tiled=args.tiled, fused_pointwise=args.fused_pointwise,
                      prompt_graph=args.prompt_graph, screen_head=args.screen_head, block_delta=args.block_delta, **result)
        record["prefill_tokens_s"] = result["timing"]["prefill_tokens_s"]["median"]
        record["gpu_access"] = args.gpu_access
        if args.preset:
            record["preset"] = args.preset
        record.update(model_load_s=model_load_s,request_setup_s=startup_s)
        if background_ple is not None:
            table = model.layers[1].ple.ple_embedding.ngram_embedding
            ple_pages = (background_ple.result() if background_ple.done() else dict(pending=True))
            ple_pages.update(asynchronous=True, ready_at_setup=ready_at_setup,
                             shared_mappings={t.data_ptr() for t in table.tables.values()} == mappings)
        if ple_pages is not None:
            record["ple_prefault"] = ple_pages
        if deterministic_prefill:
            record["prefill_deterministic_onednn"] = True
        if args.deterministic_onednn is not None:
            record["deterministic_onednn"] = args.deterministic_onednn
        if args.profile_prompt_ple:
            record["ple_lookups_including_warmup"] = ple_samples
        if args.parallel_prompt_ple:
            record["parallel_prompt_ple"] = True
        if args.long_prefill:
            record["long_prompt_layer_calls"] = sum(layer.linear_attn.long_prompt_calls for layer in model.layers
                                                  if hasattr(layer, "linear_attn"))
        if args.count_routes or args.dense_rows == 16:
            record.update(count_routes=args.count_routes,expert_rows=args.expert_rows,dense_rows=args.dense_rows)
        if args.screen_w8_head:
            record["screen_w8_head"] = True
            record["head_index_bytes"] = screen_head.index.nbytes
        if args.reverse_delta_merge:
            record["reverse_delta_merge"] = True
        if args.fp32_logits:
            record["logits_dtype"] = "float32"
        if loader is not None:
            record["dense_w8_scope"] = args.dense_w8_scope if args.dense_w8 else "head"
            record["dense_quantizer"] = "min-weight-sse-v1" if args.w8_scale_search else "absmax"
            record["head_format"] = f"W8A16 group{head.in_features // head.scales.size(1)}"
            record["dense_storage"] = dict(matrices=loader.matrices, weight_bytes=loader.payload_bytes,
                                           scale_bytes=loader.scale_bytes)
        if args.delta_fixed_stride:
            record["delta_fixed_stride"] = True
        if args.qsa_fixed_stride:
            record["qsa_fixed_stride"] = True
        if args.qsa_merged_bf16:
            record["qsa_merged_bf16"] = True
        if args.short_attention:
            record["short_attention"] = True
        if args.fused_hc_up:
            record["fused_hc_up"] = True
        if args.direct_expert_input:
            record["direct_expert_input"] = True
        if args.direct_expert_input or args.xmx_experts:
            record["routed_intermediate_dtype"] = "bfloat16" if args.expert_bf16_intermediate else "float32"
        if args.dense_w8_scope == "hc-both-head":
            record["hc_down_group"] = args.hc_down_group
            record["dense_format"] = f"W8A16 HC down group{args.hc_down_group}, HC up and head group{32 if args.hc_up_head_g32 else 128}"
        if args.dense_w8_scope == "head":
            record["dense_format"] = "BF16 HC, W8A16 head group" + str(head.in_features // head.scales.size(1))
        if args.hc_up_head_g32:
            record["hc_up_head_g32"] = True
        if args.router_w8_g32:
            record["router_w8_g32"] = True
            record["dense_format"] += ", router group32"
        if args.delta_w8_g32:
            record["delta_w8_g32"] = args.delta_w8_g32
            record["dense_format"] += f", DeltaNet {args.delta_w8_g32} group32"
        if args.qsa_w8_g32:
            record["qsa_w8_g32"] = True
            record["dense_format"] += ", QSA group32"
        if args.qsa_out_w8_g32:
            record["qsa_out_w8_g32"] = True
            record["dense_format"] += ", QSA output group32"
        if args.shared_w8_g32:
            record["shared_w8_g32"] = True
            record["dense_format"] += ", shared expert group32"
        if args.fused_route:
            record["fused_route"] = True
        if args.preset == "fidelity":
            record["fp32_routing"] = fp32_routing
        if args.shared_fixed_stride:
            record["shared_fixed_stride"] = True
        if args.compare:
            from qwen4_timing import compare_ranges, compare_steady
            other = json.loads(args.compare.read_text())
            for key in ("checkpoint", "prompt", "ids", "mtp", "ple"):
                if record[key] != other[key]:
                    raise ValueError(f"W4 comparison differs in {key}: {record[key]} vs {other[key]}")
            if min(record["repetitions"], other.get("repetitions", 1)) >= 5:
                for key in ("gpu_access", "device", "warmup_prompt", "context", "kv_dtype", "decode_steps"):
                    if record.get(key) != other.get(key):
                        raise ValueError(f"timing protocols differ in {key}")
                record["steady_range_comparison"] = {
                    k:compare_steady(record["requests"], other.get("requests", []), k)
                    for k in ("prefill_tokens_s", "decode_tokens_s")
                }
                record["range_comparison"] = {k: compare_ranges(record["timing"][k], other["timing"][k])
                                              for k in ("prefill_tokens_s", "decode_tokens_s")}
        print(json.dumps(record))


if __name__ == "__main__":
    main()
