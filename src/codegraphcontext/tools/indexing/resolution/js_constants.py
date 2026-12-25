# src/codegraphcontext/tools/indexing/resolution/js_constants.py
"""The text of a JavaScript or TypeScript expression that can have only one: `SERVICE + "Login"`.

It may be put together from literals, templates, constants, properties of a constant object and members of
an enum, from this module or an imported one. A variable that is not `const`, a parameter or the result of a
call may be anything, so an expression with one of them has no known text.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

from ...languages.js_reexports import binding_imports
from .javascript_import_targets import JavascriptImportTargets
from .python_import_targets import _resolved_posix

_WRAPPERS = ("parenthesized_expression", "as_expression", "satisfies_expression", "non_null_expression")
_ESCAPES = {"n": "\n", "t": "\t", "r": "\r", "b": "\b", "f": "\f", "v": "\v"}
_MAX_DEPTH = 32
_ASSIGNED = re.compile(r"(?<![\w$])([\w$]+)\s*(?:\.\s*([\w$]+)|\[[^\[\]\n]*\])\s*=(?![=>])")  # `NAMES.login = ...`

_Place = Tuple[str, Any]  # path of a file, node in it


class JsConstants:
    def __init__(self, all_file_data: List[Dict[str, Any]]):
        self.files = {_resolved_posix(data["path"]): data for data in all_file_data}
        self.targets = JavascriptImportTargets(all_file_data)
        self._imports: Dict[str, Dict[str, Dict[str, Any]]] = {}  # path -> local name -> import
        self._properties: Dict[Tuple[str, int, int], Dict[str, Any]] = {}
        self._assigned: Dict[str, set] = {}  # path -> (object, property), the latter None if it is not known

    def first_arguments(self, path: str, method: str) -> Dict[Tuple[int, str], Optional[str]]:
        """(line, first argument as written) of the calls `x.method(...)` in a file -> the text of the argument."""
        found, queue = {}, list(self.targets.trees(path))
        while queue:
            node = queue.pop()
            queue.extend(node.named_children)
            called = node.child_by_field_name("function") if node.type == "call_expression" else None
            if called and called.type == "await_expression":  # `await f<T>(x)` is read as a call of `await f`
                called = called.named_children[0]
            name = called.child_by_field_name("property") if called and called.type == "member_expression" else None
            arguments = node.child_by_field_name("arguments") if name and _text(name) == method else None
            if arguments and arguments.named_children:
                argument = arguments.named_children[0]
                found[(name.start_point[0] + 1, _text(argument))] = self.text((path, argument))
        return found

    def text(self, place: Optional[_Place], depth: int = 0) -> Optional[str]:
        """The text an expression always has, None if that is not known."""
        if place is None or depth > _MAX_DEPTH:
            return None
        (path, node), parts = place, None
        if node.type in _WRAPPERS:
            parts = [self.text((path, node.named_children[0]), depth + 1)]
        elif node.type in ("string", "template_string"):
            parts = [
                self.text((path, child.named_children[0]), depth + 1)
                if child.type == "template_substitution"
                else _unescaped(child)
                for child in node.named_children
            ]
        elif node.type == "binary_expression" and _text(node.child_by_field_name("operator")) == "+":
            parts = [self.text((path, node.child_by_field_name(side)), depth + 1) for side in ("left", "right")]
        elif node.type in ("identifier", "member_expression", "subscript_expression"):
            return self.text(self._value(path, node, depth + 1), depth + 1)
        return None if parts is None or None in parts else "".join(parts)

    def _value(self, path: str, node, depth: int) -> Optional[_Place]:
        """What *node*, a constant or a property of one, is declared with."""
        if depth > _MAX_DEPTH:
            return None
        if node.type in _WRAPPERS:
            return self._value(path, node.named_children[0], depth + 1)
        if node.type == "identifier":
            found = self._declared(path, node)
            return found and self._value(*found, depth + 1)
        if node.type not in ("member_expression", "subscript_expression"):
            return path, node
        holder, index = node.child_by_field_name("object"), node.child_by_field_name("index")
        name = self.text((path, index), depth + 1) if index else _text(node.child_by_field_name("property"))
        module, original = self._imported(path, _text(holder))
        if module and original == "*":
            found = self._exported(module, name)
        else:
            held = self._value(path, holder, depth + 1)
            found = held and self._property(*held, name)
        return found and self._value(*found, depth + 1)

    def _property(self, path: str, node, name: str) -> Optional[_Place]:
        """The value of the property *name* of an object, or of the member of an enum."""
        if node.type == "call_expression" and _text(node.child_by_field_name("function")) == "Object.freeze":
            node = next(iter(node.child_by_field_name("arguments").named_children), node)
        at = path, node.start_byte, node.end_byte
        if at not in self._properties:
            self._properties[at] = self._read_properties(path, node)
        found = self._properties[at].get(name)
        if found is None:
            return None
        return self._declared(path, found) if found.type == "shorthand_property_identifier" else (path, found)

    def _read_properties(self, path: str, node) -> Dict[str, Any]:
        """name -> value of the properties that an object always has, or of the members of an enum."""
        found: Dict[str, Any] = {}
        for entry in node.named_children if node.type in ("object", "enum_body") else ():
            key = entry.child_by_field_name("key") or entry.child_by_field_name("name")
            if entry.type == "spread_element" or key and key.type == "computed_property_name":
                return {}  # it may be any
            name = _text(key or entry).strip("\"'")
            found[name] = None if name in found else entry.child_by_field_name("value") or entry
        holder = node.parent
        while holder and holder.type in (*_WRAPPERS, "arguments", "call_expression"):  # `Object.freeze({...})`
            holder = holder.parent
        if holder and holder.type == "variable_declarator":
            if path not in self._assigned:
                texts = map(_text, self.targets.trees(path))
                self._assigned[path] = {match.groups() for text in texts for match in _ASSIGNED.finditer(text)}
            changed = {name for of, name in self._assigned[path] if of == _text(holder.child_by_field_name("name"))}
            return {} if None in changed else {name: value for name, value in found.items() if name not in changed}
        return found

    def _declared(self, path: str, node) -> Optional[_Place]:
        """What the constant is declared with that the name *node* means where it stands."""
        declaration = self.targets.declarations(path).of(node)
        if declaration:
            value = _constant(declaration)
            return value and (path, value)
        module, original = self._imported(path, _text(node))
        return self._exported(module, original) if module and original != "*" else None

    def _imported(self, path: str, name: str) -> Tuple[Optional[str], str]:
        """(the module *name* is imported from, its name there)."""
        if path not in self._imports:
            imports = reversed(list(binding_imports(self.files[path])))
            self._imports[path] = {imp.get("alias") or imp.get("name"): imp for imp in imports}
        imp = self._imports[path].get(name)
        return (self.targets.module(path, imp.get("source")), imp["name"]) if imp else (None, "")

    def _exported(self, module: str, name: str) -> Optional[_Place]:
        """What the constant is declared with that a module exports as *name*, maybe from another one."""
        found = self.targets.function(module, name, lambda path, local: bool(self.targets.declarations(path).at_top(local)))
        value = _constant(self.targets.declarations(found[0]).at_top(found[1])) if isinstance(found, tuple) else None
        return value and (found[0], value)


def _text(node) -> str:
    return node.text.decode("utf-8", errors="ignore")


def _unescaped(node) -> Optional[str]:
    """What a part of a string stands for, None for a character by its number."""
    if node.type != "escape_sequence":
        return _text(node)
    escaped = _text(node)[1:]
    return None if escaped[:1] in "xu0123456789" else _ESCAPES.get(escaped, escaped)


def _constant(declaration) -> Optional[Any]:
    """The expression that a constant is declared with, or the members of an enum, None for anything else."""
    if declaration.type == "enum_declaration":
        return declaration.child_by_field_name("body")
    if declaration.type != "variable_declarator" or declaration.child_by_field_name("name").type != "identifier":
        return None
    return declaration.child_by_field_name("value") if _text(declaration.parent).startswith("const") else None
