import hashlib
import importlib.abc
import importlib.util
import sys
from pathlib import Path

class _Gemma4ParserFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname != 'vllm.tool_parsers.gemma4_tool_parser':
            return None
        source = Path(__file__).with_name('gemma4_tool_parser.py')
        if hashlib.sha256(source.read_bytes()).hexdigest() != 'dcf7cab7c6864d4b8c048dfab3c07d6761499ffeb2af2d5d938f4b7b24273e51':
            raise ImportError('Frozen Gemma4 parser overlay changed')
        return importlib.util.spec_from_file_location(fullname, source)

sys.meta_path.insert(0, _Gemma4ParserFinder())
