"""Credential precedence, hidden prompting and errors; no real Key or live API."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch, Mock
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from agent_framework import credentials as c


class CredentialTests(unittest.TestCase):
    def test_environment_overrides_store_without_prompt(self):
        with patch.dict(c.os.environ, {"DEEPSEEK_API_KEY": "test-env-token"}), patch.object(c, "read_saved_key") as read, patch.object(c, "prompt_key") as prompt:
            self.assertEqual(c.get_deepseek_key(), "test-env-token")
            read.assert_not_called()
            prompt.assert_not_called()

    def test_saved_key_needs_no_prompt_or_write(self):
        with patch.dict(c.os.environ, {"DEEPSEEK_API_KEY": ""}), patch.object(c.os, "name", "nt"), patch.object(c, "read_saved_key", return_value="test-saved-token"), patch.object(c, "prompt_key") as prompt, patch.object(c, "save_key") as save:
            self.assertEqual(c.get_deepseek_key(), "test-saved-token")
            prompt.assert_not_called()
            save.assert_not_called()

    def test_first_hidden_input_saved_once(self):
        with patch.dict(c.os.environ, {"DEEPSEEK_API_KEY": ""}), patch.object(c.os, "name", "nt"), patch.object(c, "read_saved_key", return_value=None), patch.object(c, "prompt_key", return_value="test-input-token"), patch.object(c, "save_key") as save:
            self.assertEqual(c.get_deepseek_key(), "test-input-token")
            save.assert_called_once_with("test-input-token")

    def test_absent_read_and_delete_are_harmless(self):
        api = Mock()
        error = RuntimeError("fixture")
        error.winerror = 1168
        api.CredRead.side_effect = error
        api.CredDelete.side_effect = error
        with patch.object(c, "_api", return_value=api):
            self.assertIsNone(c.read_saved_key())
            self.assertFalse(c.delete_saved_key())

    def test_storage_error_never_echoes_secret(self):
        api = Mock()
        api.CredWrite.side_effect = RuntimeError("test-private-token")
        with patch.object(c, "_api", return_value=api), self.assertRaises(RuntimeError) as caught:
            c.save_key("test-private-token")
        self.assertNotIn("test-private-token", str(caught.exception))

    def test_key_validation_and_noninteractive_prompt(self):
        for value in ("", "hello\nworld", "a" * 2561):
            with self.assertRaises(ValueError):
                c._key(value)
        with patch.object(c.sys.stdin, "isatty", return_value=False), patch.object(c, "getpass") as prompt:
            with self.assertRaises(RuntimeError):
                c.prompt_key()
            prompt.assert_not_called()

    def test_blob_decoding_and_fixed_application_target(self):
        api = Mock()
        api.CredRead.return_value = {"CredentialBlob": "test-token".encode("utf-16-le")}
        with patch.object(c, "_api", return_value=api):
            self.assertEqual(c.read_saved_key(), "test-token")
        api.CredRead.assert_called_once_with(c.TARGET, api.CRED_TYPE_GENERIC)


if __name__ == "__main__":
    unittest.main()
