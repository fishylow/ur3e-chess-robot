"""Panel configuration file: panel/config.toml (site values, git-ignored) if present, else panel/config.example.toml."""
from pathlib import Path
import tomllib

HERE = Path(__file__).resolve().parent
SITE_CONFIG = HERE/'config.toml'
EXAMPLE_CONFIG = HERE/'config.example.toml'


def config_path(path=None):
    """The file to load: `path` if given, else config.toml if it exists, else config.example.toml."""
    if path:
        return Path(path)
    return SITE_CONFIG if SITE_CONFIG.is_file() else EXAMPLE_CONFIG


def is_example(path):
    return Path(path).resolve() == EXAMPLE_CONFIG.resolve()


def read_config(path=None):
    return tomllib.loads(config_path(path).read_text(encoding='utf-8'))
