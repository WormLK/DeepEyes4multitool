"""
Download DeepEyes training data from Hugging Face.

Usage:
    python scripts/prepare_data.py
    python scripts/prepare_data.py --data-dir ./datas

This script only downloads the dataset files from
ChenShawn/DeepEyes-Datasets-47k into the local data directory. DeepEyes does
not document an additional preprocessing step in README.md, so the downloaded
files are left unchanged.
"""

import argparse
import os
import shutil
import subprocess
import sys
import socket
from urllib.error import URLError
from urllib.request import ProxyHandler, build_opener, install_opener, urlopen


DEFAULT_HF_REPO = "ChenShawn/DeepEyes-Datasets-47k"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download DeepEyes training data.")
    parser.add_argument(
        "--data-dir",
        default="./datas",
        help="Directory where the Hugging Face dataset will be downloaded.",
    )
    parser.add_argument(
        "--hf-repo",
        default=DEFAULT_HF_REPO,
        help="Hugging Face dataset repo id.",
    )
    parser.add_argument(
        "--include",
        nargs="*",
        default=None,
        help="Optional Hugging Face include patterns, e.g. '*.parquet' 'images/*'.",
    )
    parser.add_argument(
        "--exclude",
        nargs="*",
        default=None,
        help="Optional Hugging Face exclude patterns.",
    )
    parser.add_argument(
        "--force-download",
        action="store_true",
        help="Force re-download even if files already exist in the cache.",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=8,
        help="Maximum number of parallel workers used by the Hugging Face downloader.",
    )
    parser.add_argument(
        "--no-proxy",
        action="store_true",
        help="Ignore proxy environment variables when invoking the Hugging Face CLI.",
    )
    parser.add_argument(
        "--diagnose-network",
        action="store_true",
        help="Print proxy and DNS diagnostics before attempting the download.",
    )
    parser.add_argument(
        "--enable-xet",
        action="store_true",
        help="Allow Hugging Face Hub to use Xet-backed transfers.",
    )
    return parser.parse_args()


def find_hf_command() -> str | None:
    return shutil.which("hf") or shutil.which("huggingface-cli")


def get_proxy_env() -> dict[str, str]:
    keys = [
        "http_proxy",
        "https_proxy",
        "all_proxy",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "HF_HUB_ENABLE_HF_TRANSFER",
        "HF_HOME",
        "HF_HUB_CACHE",
        "HF_HUB_DISABLE_XET",
    ]
    return {k: v for k, v in os.environ.items() if k in keys and v}


def diagnose_network() -> None:
    print("Network diagnostics:")
    proxy_env = get_proxy_env()
    if proxy_env:
        print("  Proxy-related environment variables:")
        for key in sorted(proxy_env):
            print(f"    {key}={proxy_env[key]}")
    else:
        print("  No proxy-related environment variables are set.")

    for host, port, label in [
        ("127.0.0.1", 7890, "local proxy"),
    ]:
        try:
            with socket.create_connection((host, port), timeout=5):
                print(f"  {label}: reachable ({host}:{port})")
        except Exception as exc:  # noqa: BLE001
            print(f"  {label}: unreachable ({host}:{port}) -> {type(exc).__name__}: {exc}")

    print("  Direct Hugging Face reachability (without proxy):")
    try:
        with socket.create_connection(("huggingface.co", 443), timeout=5):
            print("    direct: reachable (this machine can resolve and connect without proxy)")
    except Exception as exc:  # noqa: BLE001
        print(f"    direct: unreachable -> {type(exc).__name__}: {exc}")

    print("  Proxy-mediated Hugging Face request:")
    proxy_map = {}
    if os.environ.get("http_proxy"):
        proxy_map["http"] = os.environ["http_proxy"]
    if os.environ.get("https_proxy"):
        proxy_map["https"] = os.environ["https_proxy"]
    if os.environ.get("HTTP_PROXY"):
        proxy_map["http"] = os.environ["HTTP_PROXY"]
    if os.environ.get("HTTPS_PROXY"):
        proxy_map["https"] = os.environ["HTTPS_PROXY"]

    if not proxy_map:
        print("    skipped: no HTTP(S) proxy variables are set")
    else:
        try:
            opener = build_opener(ProxyHandler(proxy_map))
            install_opener(opener)
            with urlopen("https://huggingface.co", timeout=10) as resp:
                print(f"    proxy: reachable (status={getattr(resp, 'status', 'unknown')})")
        except URLError as exc:
            print(f"    proxy: unreachable -> {type(exc).__name__}: {exc}")
        except Exception as exc:  # noqa: BLE001
            print(f"    proxy: unreachable -> {type(exc).__name__}: {exc}")

    print(
        "  Interpretation: if direct is unreachable but proxy is reachable, "
        "the environment is behaving as expected for a proxy-only setup."
    )


def build_download_cmd(args: argparse.Namespace, data_dir: str) -> list[str]:
    hf_cmd = find_hf_command()
    if hf_cmd is None:
        print(
            "Error: neither `hf` nor `huggingface-cli` was found. "
            "Please install or upgrade `huggingface_hub` and make sure the "
            "Hugging Face CLI is in PATH.",
            file=sys.stderr,
        )
        sys.exit(1)

    cmd = [
        hf_cmd,
        "download",
        "--repo-type",
        "dataset",
        args.hf_repo,
        "--local-dir",
        data_dir,
    ]

    if args.force_download:
        cmd.append("--force-download")

    cmd.extend(["--max-workers", str(args.max_workers)])

    for pattern in args.include or []:
        cmd.extend(["--include", pattern])

    for pattern in args.exclude or []:
        cmd.extend(["--exclude", pattern])

    return cmd


def download_dataset(args: argparse.Namespace, data_dir: str) -> None:
    print(f"Downloading dataset from {args.hf_repo} ...")
    print(f"Target directory: {data_dir}")

    cmd = build_download_cmd(args, data_dir)
    env = os.environ.copy()
    if not args.enable_xet:
        env["HF_HUB_DISABLE_XET"] = "1"
    env.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    if args.no_proxy:
        for key in [
            "http_proxy",
            "https_proxy",
            "all_proxy",
            "HTTP_PROXY",
            "HTTPS_PROXY",
            "ALL_PROXY",
        ]:
            env.pop(key, None)

    result = subprocess.run(cmd, check=False, env=env, capture_output=True, text=True)
    if result.stdout:
        print(result.stdout, end="" if result.stdout.endswith("\n") else "\n")
    if result.stderr:
        print(result.stderr, end="" if result.stderr.endswith("\n") else "\n", file=sys.stderr)

    combined_output = f"{result.stdout}\n{result.stderr}".lower()
    failure_markers = [
        "temporary failure in name resolution",
        "cannot be accessed",
        "dry run cannot be performed",
        "proxy error",
        "connection refused",
    ]
    if result.returncode != 0 or any(marker in combined_output for marker in failure_markers):
        print(
            "Error: dataset download did not complete successfully. "
            "Check proxy/DNS reachability before retrying.",
            file=sys.stderr,
        )
        sys.exit(result.returncode or 1)

    print("Dataset download complete.")


def main() -> None:
    args = parse_args()
    data_dir = os.path.abspath(args.data_dir)
    os.makedirs(data_dir, exist_ok=True)

    if args.diagnose_network:
        diagnose_network()

    download_dataset(args, data_dir)
    print(f"\nDeepEyes data is available at: {data_dir}")


if __name__ == "__main__":
    main()
