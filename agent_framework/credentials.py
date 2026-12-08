"""DeepSeek credential lookup; no plaintext key file and no credential enumeration."""
from getpass import getpass
import os
import sys

TARGET = "rs-change-review-agent/DeepSeekAPI"


def _api():
    if os.name != "nt":
        raise RuntimeError("Persistent credential storage requires Windows")
    try:
        import win32cred
    except ImportError:
        raise RuntimeError("Install the locked Agent environment with scripts/setup_mcp_agent.ps1") from None
    return win32cred


def _key(value):
    value = value.strip()
    if not value or any(char.isspace() for char in value) or len(value.encode("utf-16-le")) > 2560:
        raise ValueError("API Key must be nonempty, contain no whitespace and fit Windows credential limits")
    return value


def read_saved_key():
    api = _api()
    try:
        item = api.CredRead(TARGET, api.CRED_TYPE_GENERIC)
    except Exception as exc:
        if getattr(exc, "winerror", None) == 1168:
            return None
        raise RuntimeError("Cannot read this application's Windows credential") from None
    try:
        blob = item["CredentialBlob"]
        return _key(blob.decode("utf-16-le") if isinstance(blob, bytes) else blob)
    except (ValueError, TypeError, KeyError, AttributeError):
        raise RuntimeError("Saved credential is unreadable; replace it with manage_deepseek_key.py --set") from None


def save_key(value):
    value = _key(value)
    api = _api()
    try:
        api.CredWrite({"Type": api.CRED_TYPE_GENERIC, "TargetName": TARGET,
            "UserName": "DeepSeekAPI", "CredentialBlob": value,
            "Persist": api.CRED_PERSIST_LOCAL_MACHINE,
            "Comment": "Local remote sensing Agent API credential"}, 0)
    except Exception:
        raise RuntimeError("Cannot save this application's Windows credential") from None


def delete_saved_key():
    api = _api()
    try:
        api.CredDelete(TARGET, api.CRED_TYPE_GENERIC, 0)
        return True
    except Exception as exc:
        if getattr(exc, "winerror", None) == 1168:
            return False
        raise RuntimeError("Cannot delete this application's Windows credential") from None


def prompt_key():
    if not sys.stdin.isatty():
        raise RuntimeError("Run in an interactive terminal to enter the hidden Key, or set DEEPSEEK_API_KEY")
    return _key(getpass("请输入 DeepSeek API Key（输入不显示）："))


def get_deepseek_key():
    env_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if env_key:
        return _key(env_key)
    if os.name == "nt":
        saved = read_saved_key()
        if saved:
            print("已读取本机保存的 DeepSeek Key。", flush=True)
            return saved
    value = prompt_key()
    if os.name == "nt":
        save_key(value)
        print("Key 已保存到当前 Windows 用户的凭据管理器，后续自动读取。", flush=True)
    return value
