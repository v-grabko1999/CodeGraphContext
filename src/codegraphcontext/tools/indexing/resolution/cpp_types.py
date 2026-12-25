# src/codegraphcontext/tools/indexing/resolution/cpp_types.py
"""The types of C++ expressions, as far as the indexed source tells them.

`cpp_type_facts.py` says what every file declares; this finds the class of the operand of a call and
the method it selects. The standard library is known by the few templates that hand a type of the
program back (`std::unique_ptr<T>`, `std::vector<T>`). A type that is not to be told is None.

Values:
    ("class", names, arguments)   a class of the index
    ("std", name, arguments)      a class of the standard library
    ("ptr", value)
    ("external", name)            a class or function that is not in the index
    ("prim", "int")
"""

from __future__ import annotations

import posixpath
import re
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Dict, FrozenSet, Iterable, List, Optional, Tuple

from ...languages.cpp_type_facts import PRIMITIVES, primitive
from ...languages.packed import unpack
from .c_conditions import CompiledLines, without_comments
from .python_import_targets import _resolved_posix

Names = Tuple[str, ...]
Target = Tuple[str, str, int]  # (path, name, line)

_EXTERNAL = ("external", "")
_NOWHERE: FrozenSet[str] = frozenset()
_HANDLES = frozenset({"unique_ptr", "shared_ptr", "optional"})
_SEQUENCES = frozenset(
    """vector array deque list forward_list set multiset unordered_set unordered_multiset span initializer_list
    queue stack priority_queue""".split()
)
_MAPS = frozenset({"map", "multimap", "unordered_map", "unordered_multimap"})
_STANDARD = _HANDLES | _SEQUENCES | _MAPS | frozenset({"string", "pair", "tuple", "function", "weak_ptr", "mutex", "thread"})
_HEADERS = (".h", ".hh", ".hpp", ".hxx", ".inl", ".inc", ".ipp", ".tcc")
# the words of a file name that tell the platform it is for, and that it is no part of the program itself
_PLATFORMS = {
    "windows": frozenset({"win", "win32", "win64", "windows", "winnt", "mingw", "msvc"}),
    "darwin": frozenset({"mac", "macos", "osx", "darwin", "apple", "ios", "cocoa"}),
    "android": frozenset({"android"}),
    "freebsd": frozenset({"freebsd", "netbsd", "openbsd", "bsd"}),
    "solaris": frozenset({"solaris", "sunos", "aix", "hpux"}),
    "linux": frozenset({"linux", "posix", "unix", "gtk", "x11"}),
}
_STAND_INS = frozenset({"fake", "fakes", "mock", "mocks", "stub", "stubs", "dummy", "test", "tests", "unittest"})
_OTHER_SENSE = frozenset({"mac", "win", "apple"})  # `net/mac.cpp` may be about addresses, unlike `clock_mac.cpp`
_LEADING = re.compile(r"^(?:\.{1,2}/)+")
_OF_THE_COMPILER = frozenset({"experimental", "ext", "parallel", "tr1", "tr2"})  # `#include <experimental/filesystem>`
_ELEMENTS = frozenset({"front", "back", "top", "at", "value", "operator[]"})
_ITERATORS = frozenset({"begin", "end", "cbegin", "cend", "rbegin", "rend", "find", "lower_bound", "upper_bound"})
_SAME = frozenset({"move", "forward", "ref", "cref", "as_const", "exchange", "min", "max"})


def _words(path: str, is_caller: bool = False) -> FrozenSet[str]:
    """`src`, `clock` and `fake` of `src/clock_fake.cc`."""
    words = set()
    for part in posixpath.splitext(path)[0].lower().split("/"):
        of_part = re.split(r"[^a-z0-9]+", part)
        if not is_caller or len(of_part) > 1 or part not in _OTHER_SENSE:
            words.update(of_part)
    return frozenset(words)


class _File:
    def __init__(self, path: str, facts: Dict[str, Any]):
        self.path = path
        self.packed_body = facts["body"]
        self.is_partial = facts["is_partial"]


class _Function:
    __slots__ = ("file", "names", "tparams", "result", "types", "required", "line", "is_defined", "linkage", "more")

    def __init__(self, file: _File, entry: tuple):
        self.file = file
        (
            self.names,
            self.tparams,
            self.result,
            self.types,
            self.required,
            self.line,
            self.is_defined,
            self.linkage,
            self.more,
        ) = entry


class _Class:
    __slots__ = ("file", "names", "tparams", "bases", "fields")

    def __init__(self, file: _File, entry: tuple):
        self.file = file
        self.names, self.tparams, self.bases, self.fields, _ = entry


class CppTypes:
    def __init__(
        self,
        all_file_data: Iterable[Dict[str, Any]],
        rank: Optional[Callable[[str, List[Target]], Optional[Target]]] = None,
    ):
        """*rank* may choose among definitions of the same function for a caller path."""
        self.body = lru_cache(maxsize=64)(lambda file: unpack(file.packed_body))
        self.files: Dict[str, _File] = {}
        self.classes: Dict[Names, List[_Class]] = defaultdict(list)
        self.functions: Dict[Names, List[_Function]] = defaultdict(list)
        self.aliases: Dict[Names, List[tuple]] = defaultdict(list)
        self.values: Dict[Names, List[tuple]] = defaultdict(list)
        # last part of a name -> file -> the full names it declares
        self.by_last: Dict[str, Dict[str, Dict[Names, None]]] = defaultdict(lambda: defaultdict(dict))
        self.namespaces: Dict[Names, set] = defaultdict(set)  # and the files they are in
        self.specialized: set = set()  # names of the templates with a `template <> struct V<int>`
        self._includes: Dict[str, List[str]] = {}
        self._included = lru_cache(maxsize=1024)(self._all_included)
        self._rank = rank
        self._depth = self._cuts = 0
        self._open: set = set()  # aliases whose type is being told
        self._cache: Dict[tuple, Any] = {}
        self._unsure: List[tuple] = []  # the keys of what is None in it only because it was nested too deep
        self._found: Dict[tuple, Optional[Names]] = {}
        self._closest: Dict[tuple, Any] = {}
        self._owners: Optional[Dict[str, List[Names]]] = None
        # (class or "", name) -> the definitions in files of which the facts miss some
        self._in_partial: Dict[Tuple[str, str], List[Target]] = defaultdict(list)
        self._texts: Dict[str, str] = {}
        self._compiled: Dict[Tuple[str, str], CompiledLines] = {}
        for data in all_file_data:
            facts = data.get("cpp_types")
            if not facts:
                continue
            path = _resolved_posix(data["path"])
            file = self.files[path] = _File(path, facts)
            self._includes[path] = [str(imp.get("name") or "").strip('<>"') for imp in data.get("imports") or ()]
            for fn in data.get("functions") or () if file.is_partial else ():
                name, owner = fn["name"].split("::")[-1], (fn.get("class_context") or "").split("::")[-1]
                self._in_partial[(owner, name)].append((path, name, fn["line_number"]))
            declared = unpack(facts["declared"])
            for entry in declared["classes"]:
                self.classes[entry[0]].append(_Class(file, entry))
                if entry[4]:
                    self.specialized.add(entry[0])
            for entry in declared["functions"]:
                self.functions[entry[0]].append(_Function(file, entry))
            for names, tparams, type_ in declared["aliases"]:
                self.aliases[names].append((file, tparams, type_))
            for names, value in declared["values"]:
                self.values[names].append((file, value))
            for names in declared["namespaces"]:
                self.namespaces[names].add(path)
        for table in (self.classes, self.functions, self.aliases, self.values):
            for names, entries in table.items():
                for entry in entries:
                    self.by_last[names[-1]][self._file_of(entry).path][names] = None
        self._by_name: Dict[str, List[str]] = defaultdict(list)
        for path in self._includes:
            self._by_name[posixpath.basename(path)].append(path)
        for names in [names for names in self.functions if len(names) > 1]:
            for function in self.functions.pop(names):
                function.names = self._class_around(names[:-1], function.file) + names[-1:]
                self.functions[function.names].append(function)
                self.by_last[names[-1]][function.file.path][function.names] = None

    def _class_around(self, names: Names, file: _File) -> Names:
        """lib::Engine for the Engine of `using namespace lib; void Engine::start() {}`."""
        if not self.namespaces.get(names, _NOWHERE).isdisjoint(self._visible_from(file.path)):
            return names
        return self._lookup(self.classes, names, (), file) or names

    # --- the target of a call ------------------------------------------------

    def target(self, path: str, number: int) -> Tuple[Optional[Target], str]:
        """(the function that call *number* of a file runs, "") or (None, what is known of it instead)."""
        file = self.files.get(path)
        if file is None:
            return None, "unknown"
        expression, where = self.body(file)["calls"][number]
        if where and not isinstance(where[-1], tuple):
            where = self._class_around(where, file)
        for key in self._unsure:
            self._cache.pop(key, None)
        self._unsure.clear()
        if expression[0] == "new":
            found = self._constructor(expression[1], expression[2], file, where)
        else:
            found = self._callee(expression, file, where)
        if isinstance(found, tuple) and found and found[0] == "functions":
            return self._overload(found[1], found[2], file, where)
        return None, "external" if found and found[0] == "external" else "unknown"

    def is_variable(self, path: str, number: int) -> bool:
        """Whether call *number* of a file calls a local variable, a lambda for example, and no function of its name."""
        if path not in self.files:
            return False
        callee = self.body(self.files[path])["calls"][number][0]
        return callee[0] == "call" and bool(callee[1]) and callee[1][0] == "var"

    def _constructor(self, type_: tuple, arguments: tuple, file: _File, where: Names):
        value = self._type(type_, file, where, {})
        if not value or value[0] != "class":
            return _EXTERNAL if value else None
        names = value[1]
        functions = self.functions.get(names + (names[-1],))
        return ("functions", functions, arguments, {}) if functions else None

    def _overload(
        self, functions: List[_Function], arguments: tuple, file: _File, where: Names
    ) -> Tuple[Optional[Target], str]:
        """The definition that suits *arguments* and the caller best."""
        count, required = len(arguments), {}
        functions = [
            f
            for f in functions
            if f.linkage not in ("static", "anonymous") or f.file.path in self._visible_from(file.path)
        ]
        functions = self._seen_overloads(functions, arguments, file, where)
        for function in functions:
            # default arguments stand in the declaration only
            size = len(function.types)
            required[size] = min(required.get(size, size), function.required)
        fitting = [
            f
            for f in functions
            if f.is_defined and required[len(f.types)] <= count and (count <= len(f.types) or f.more)
        ] or [f for f in functions if f.is_defined]
        if not fitting:
            names = functions[0].names if functions else ("",)
            unread = self._in_partial.get((names[-2] if names[:-1] in self.classes else "", names[-1]), ())
            return (unread[0], "") if len(unread) == 1 else (None, "undefined")
        if len({f.types for f in fitting}) > 1:
            scores = self._scores(fitting, arguments, file, where)
            fitting = [f for f, score in zip(fitting, scores) if score == max(scores)]
            closest = max(fitting, key=lambda f: self._nearness(file.path, f.file.path)).file
            alike, seen = {f.types for f in fitting}, {closest.path, *self._visible_from(file.path)}
            if len({f.types for f in functions if f.types in alike and f.file.path in seen}) > 1:
                return None, "ambiguous"
        if len(fitting) > 1:
            # a definition sees the declaration the file sees, one of another program does not
            visible = self._visible_from(file.path)
            headers = {f.file.path for f in functions if not f.is_defined and f.file.path in visible}
            fitting = [f for f in fitting if not headers.isdisjoint(self._visible_from(f.file.path))] or fitting
        targets = [(f.file.path, f.names[-1], f.line) for f in fitting]
        if len(targets) == 1:
            return targets[0], ""
        chosen = self._rank(file.path, targets) if self._rank else None
        if chosen:
            return chosen, ""
        targets = self._of_one_platform(targets, file.path)
        nearness = {target: self._nearness(file.path, target[0]) for target in targets}
        closest = [target for target in targets if nearness[target][:-1] == max(nearness.values())[:-1]]
        # neither a fake for tests nor the input of a generator, `lexer.in.cc`, if the real one is as near
        closest = [target for target in closest if not self._is_stand_in(target[0], file.path)] or closest
        if len({target[0] for target in closest}) > 1:
            return None, "ambiguous"
        return closest[0], ""  # `at(int)` and `at(int) const` stand side by side

    def _of_one_platform(self, targets: List[Target], caller: str) -> List[Target]:
        """The *targets* that a build with *caller* has: those for its platform, `proc-win32.cc` or `win32/proc.cc`, by
        default for Linux, in the branches of `#if` that are compiled there."""
        shared = len(posixpath.commonpath([posixpath.dirname(path) for path in (caller, *(t[0] for t in targets))]))
        own = _words(caller[shared:], is_caller=True)
        platform = next((system for system, words in _PLATFORMS.items() if own & words), "linux")

        def fits(target: Target) -> bool:
            words = _words(target[0][shared:])
            others = any(words & names for system, names in _PLATFORMS.items() if system != platform)
            return not others or bool(words & _PLATFORMS[platform])

        targets = [target for target in targets if fits(target)] or targets
        return [target for target in targets if self._is_compiled(target, platform)] or targets

    @staticmethod
    def _is_stand_in(path: str, caller: str) -> bool:
        words, own = (_words(posixpath.basename(name)) for name in (path, caller))
        return ".in." in posixpath.basename(path) or bool(words & _STAND_INS) and not own & _STAND_INS

    def _is_compiled(self, target: Target, platform: str) -> bool:
        path, _, line = target
        if (path, platform) not in self._compiled:
            tags = frozenset({platform, "amd64", *({"unix"} if platform != "windows" else ())})
            self._compiled[(path, platform)] = CompiledLines(path, tags, {}, self._text, lambda _file, _name: None)
        return (path, line) in self._compiled[(path, platform)]

    def _text(self, path: str) -> str:
        if path not in self._texts:
            try:
                self._texts[path] = without_comments(Path(path).read_text(encoding="utf-8", errors="ignore"))
            except OSError:
                self._texts[path] = ""
        return self._texts[path]

    def _seen_overloads(
        self, functions: List[_Function], arguments: tuple, file: _File, where: Names
    ) -> List[_Function]:
        """*functions* without the overloads of another program, if the file sees a declaration of its own."""
        visible = self._visible_from(file.path)
        headers = {f.file.path for f in functions if f.file.path in visible}
        seen = {f.types for f in functions if f.file.path in headers}
        defined = {f.types for f in functions if f.is_defined}
        # a definition may spell the types in another way than the declaration
        respelled = {len(types) for types in seen - defined}
        own = [f for f in functions if f.types in seen or len(f.types) in respelled]
        # and sees that declaration, which one of another program with as many parameters does not
        near = [f for f in own if f.types in seen or not headers.isdisjoint(self._visible_from(f.file.path))]
        own = near if any(f.is_defined for f in near) else own
        if len(own) == len(functions) or not any(f.is_defined for f in own):
            return functions
        # what stands next to such a definition is of this program too: `template <> void f(int)`
        files = {f.file.path for f in own if f.is_defined and not headers.isdisjoint(self._visible_from(f.file.path))}
        own = [f for f in functions if f in own or f.file.path in files]
        is_partial = any(path in self.files and self.files[path].is_partial for path in visible)
        if is_partial:
            # a header has declarations that the parser could not read: one of them may take the arguments better
            wider = [f for f in functions if f in own or not visible.isdisjoint(self._visible_from(f.file.path))]
            if max(self._scores(wider, arguments, file, where)) > max(self._scores(own, arguments, file, where)):
                return wider
        return own

    def _scores(self, functions: List[_Function], arguments: tuple, file: _File, where: Names) -> List[float]:
        values = [self._value(argument, file, where) if argument else None for argument in arguments]
        return [self._score(f, values) for f in functions]

    def _score(self, function: _Function, values: list) -> float:
        score = 0.0
        for type_, value in zip(function.types, values):
            expected = self._type(type_, function.file, function.names[:-1], {})
            if not expected or not value or value == _EXTERNAL:
                continue
            kinds = {expected[0], value[0]}
            if type_[0] == "name" and len(type_[1]) == 1 and type_[1][0] in function.tparams:
                score += 1.5  # better than a conversion
            elif expected == value or "ptr" not in kinds and expected[1] == value[1]:
                score += 2
            elif "external" in kinds:
                continue
            elif value == ("ptr", ("prim", "char")) and expected[:2] == ("std", "string") or kinds == {"prim"}:
                score += 1
            elif len(kinds) == 2 and not kinds.isdisjoint({"class", "prim"}):
                score -= 1
        return score

    def _nearness(self, caller: str, path: str) -> tuple:
        common = posixpath.commonpath([caller, path]) if caller[:1] == path[:1] else ""
        visible, unread = self._included(caller)
        return path == caller, path in visible, self._is_unread(path, unread), len(common), path

    @staticmethod
    def _is_unread(path: str, unread: FrozenSet[str]) -> bool:
        """Whether a file may be seen through one of the *unread* includes."""
        return bool(unread) and path.endswith(_HEADERS) and any(directory in path for directory in unread)

    def _visible_from(self, path: str) -> FrozenSet[str]:
        """*path* and the indexed files it includes."""
        return self._included(path)[0]

    def _all_included(self, path: str) -> Tuple[FrozenSet[str], FrozenSet[str]]:
        """(the files, "/Eigen/" for each `<Eigen/Core>` that is not in the index, for want of an extension)."""
        seen, unread, queue = {path}, set(), [path]
        while queue:
            current = queue.pop()
            for name in self._includes.get(current, ()):
                beside = posixpath.normpath(posixpath.join(posixpath.dirname(current), name))
                name = _LEADING.sub("", name)  # `../inc/foo.h` may start from a directory of -I
                found = [beside] if beside in self._includes else [
                    file for file in self._by_name.get(posixpath.basename(name), ()) if file.endswith("/" + name)
                ]
                if not found and "/" in name and "." not in name and name.split("/")[0] not in _OF_THE_COMPILER:
                    unread.add("/" + posixpath.dirname(name) + "/")
                for file in found:
                    if file not in seen:
                        seen.add(file)
                        queue.append(file)
        return frozenset(seen), frozenset(unread)

    # --- names ---------------------------------------------------------------

    def _lookup(self, table: Dict[Names, list], names: Names, where: Names, file: _File) -> Optional[Names]:
        """The full name *names* has where it is used, looked up as C++ does, then as `using namespace` may allow."""
        if names[0] == "":
            return names[1:] if names[1:] in table else None
        key = (id(table), names, where, file.path)
        if key not in self._found:
            self._found[key] = self._looked_up(table, names, where, file.path)
        return self._found[key]

    def _looked_up(self, table: Dict[Names, list], names: Names, where: Names, path: str) -> Optional[Names]:
        (visible, unread), declaring = self._included(path), self.by_last.get(names[-1], {})
        for size in range(len(where), -1, -1):
            full = where[:size] + names
            # a header may count on what is included before it, and `API void f();` is not read as a declaration
            if full in table and (
                table is self.functions
                or path.endswith(_HEADERS)
                or any(
                    file in visible or self._is_unread(file, unread)
                    for file in (self._file_of(entry).path for entry in table[full])
                )
            ):
                return full
        found = {
            full
            for file in (visible if len(visible) < len(declaring) else declaring)
            if file in visible and file in declaring
            for full in declaring[file]
            if full in table
            and full[-len(names) :] == names
            and not any(full[:size] in self.classes for size in range(1, len(full) - len(names) + 1))
        }
        return found.pop() if len(found) == 1 else None

    @staticmethod
    def _file_of(entry) -> _File:
        return entry[0] if isinstance(entry, tuple) else entry.file

    def _nearest(self, table: Dict[Names, list], names: Names, path: str):
        """Of several classes, aliases or variables of one name the one the file sees."""
        key = (id(table), names, path)
        if key not in self._closest:
            self._closest[key] = self._closest_of(table[names], path)
        return self._closest[key]

    def _closest_of(self, entries: list, path: str):
        return entries[0] if len(entries) == 1 else max(entries, key=lambda e: self._nearness(path, self._file_of(e).path))

    def _type(self, type_: Optional[tuple], file: _File, where: Names, env: dict):
        """The value a declared type gives."""
        if type_ is None or type_[0] == "prim":
            return type_
        if type_[0] == "ptr":
            inner = self._type(type_[1], file, where, env)
            return ("ptr", inner) if inner else None
        if type_[0] != "name" or self._depth > 40:
            return None
        _, names, arguments = type_
        if len(names) == 1 and names[0] in env:
            return env[names[0]]
        self._depth += 1
        opened = None
        try:
            given = tuple(self._type(argument, file, where, env) for argument in arguments)
            if names[0] == "std":
                return primitive(names[1]) if names[1:] and names[-1] in PRIMITIVES else ("std", names[-1], given)
            alias = self._lookup(self.aliases, names, where, file)
            class_ = self._lookup(self.classes, names, where, file) or self._nested(names, where, file)
            if alias and alias not in self._open and (not class_ or len(alias) > len(class_)):
                owner, tparams, target = self._nearest(self.aliases, alias, file.path)
                if target is None or target == type_ and not class_:
                    return None if target is None else ("external", names[-1])
                if target != type_:
                    # in `using V = std::pair<V, V>` V is another one
                    self._open.add(opened := alias)
                    return self._type(target, owner, alias[:-1], dict(zip(tparams, given)))
            if class_:
                return ("class", class_, given)
        finally:
            self._depth -= 1
            self._open.discard(opened)
        if len(names) == 1 and names[0] in PRIMITIVES:
            return primitive(names[0])
        if len(names) == 1 and names[0] in _STANDARD:
            return ("std", names[0], given)
        if any(full[-len(names) - 1 : -1] == names for full in self._methods_of(names[-1])):
            return None  # its methods are in the index, only the class could not be read
        return ("external", names[-1])

    def _methods_of(self, name: str) -> List[Names]:
        """The full names of the functions declared as `name::function`."""
        if self._owners is None:
            self._owners = defaultdict(list)
            for full in self.functions:
                if len(full) > 1:
                    self._owners[full[-2]].append(full)
        return self._owners.get(name, [])

    def _nested(self, names: Names, where: Names, file: _File) -> Optional[Names]:
        """A class named inside of a class that has it from one of its bases."""
        for size in range(len(where), 0, -1):
            if where[:size] in self.classes:
                for base in self._bases(where[:size], file, {}):
                    if base[1] + names in self.classes:
                        return base[1] + names
        return None

    def _bases(self, names: Names, file: _File, env: dict, seen: Optional[set] = None) -> List[tuple]:
        """The classes of the index *names* derives from, the closest first."""
        seen = {names} if seen is None else seen
        found = []
        if names in self.classes:
            class_ = self._nearest(self.classes, names, file.path)
            for base in class_.bases:
                value = self._type(base, class_.file, names[:-1], env)
                if value and value[0] == "class" and value[1] not in seen:
                    seen.add(value[1])
                    found.append(value)
        for value in list(found):
            found += self._bases(value[1], file, {}, seen)
        return found

    # --- values --------------------------------------------------------------

    def _value(self, expression: Optional[tuple], file: _File, where: Names):
        """The type of the value of *expression*."""
        if expression is None:
            return None
        key = (file.path, expression, where)
        if key in self._cache:
            return self._cache[key]
        if self._depth > 40:
            self._cuts += 1
            return None
        # `a.b().c()...` and `auto& b = a.b(); auto& c = b.c(); ...` from the inside out
        chain = []
        while expression is not None and key not in self._cache:
            self._cache[key] = None  # `auto x = x.next()`
            chain.append((key, expression))
            expression = self._inside(expression, file)
            key = (file.path, expression, where)
        self._depth += 1
        try:
            for key, expression in reversed(chain):
                cuts = self._cuts
                found = self._cache[key] = self._evaluate(expression, file, where)
                if found is None and cuts != self._cuts:
                    self._unsure.append(key)
        finally:
            self._depth -= 1
        return found

    def _inside(self, expression: tuple, file: _File) -> Optional[tuple]:
        """The expression whose value that of *expression* is told from first."""
        kind = expression[0]
        if kind == "var":
            return self.body(file)["vars"][expression[1]]
        if kind == "call":
            callee = expression[1]
            return callee[1] if callee and callee[0] == "field" else None
        return expression[1] if kind in ("field", "addr", "deref", "index", "element", "part", "either") else None

    def _evaluate(self, expression: tuple, file: _File, where: Names):
        kind = expression[0]
        if kind == "type":
            return self._type(expression[1], file, where, {})
        if kind == "var":
            return self._value(self.body(file)["vars"][expression[1]], file, where)
        if kind == "this":
            class_ = self._enclosing(where, file)
            return ("ptr", ("class", class_, ())) if class_ else None
        if kind == "id":
            return self._named(expression, file, where)
        if kind == "field":
            owner = self._operand(expression, file, where)
            return self._field(owner, expression[2], file)
        if kind == "call":
            return self._result(expression, file, where)
        if kind == "addr":
            inner = self._value(expression[1], file, where)
            return ("ptr", inner) if inner else None
        if kind in ("deref", "index", "element"):
            return self._inner(self._value(expression[1], file, where), kind, file)
        if kind == "part":
            whole = self._value(expression[1], file, where)
            parts = whole[2] if whole and whole[0] == "std" and whole[1] in ("pair", "tuple") else ()
            return parts[expression[2]] if expression[2] < len(parts) else None
        if kind == "either":
            return self._value(expression[1], file, where) or self._value(expression[2], file, where)
        return None

    def _enclosing(self, where: Names, file: _File) -> Optional[Names]:
        """The class around, for the body of `TEST_F(Fixture, name)` the fixture."""
        if where and isinstance(where[-1], tuple):
            given = (self._lookup(self.classes, (name,), where[:-1], file) for name in where[-1])
            return next(filter(None, given), None) or self._enclosing(where[:-1], file)
        return next((where[:size] for size in range(len(where), 0, -1) if where[:size] in self.classes), None)

    def _all_enclosing(self, where: Names, file: _File) -> List[Names]:
        found: List[Names] = []
        while (class_ := self._enclosing(where, file)) and class_ not in found:
            found.append(class_)
            where = class_[:-1]
        return found

    def _named(self, expression: tuple, file: _File, where: Names):
        """The value of a field of the enclosing class or of a variable outside of functions."""
        names = expression[1]
        for class_ in self._all_enclosing(where, file) if len(names) == 1 else ():
            if self._holder(("class", class_, ()), names[0], file):
                return self._field(("class", class_, ()), names[0], file)
        full = self._lookup(self.values, names, where, file)
        if full is None:
            return _EXTERNAL if names[0] == "std" else None
        owner, value = self._nearest(self.values, full, file.path)
        return self._value(value, owner, full[:-1])

    def _operand(self, expression: tuple, file: _File, where: Names):
        """The class whose member a ("field", ...) names."""
        value = self._value(expression[1], file, where)
        if value and expression[3]:
            value = self._inner(value, "deref", file)
        base = expression[5]
        if not base:
            return value
        if value and value[0] == "class":  # `p.Base::name` looks among the bases of p first
            for class_ in (value, *self._bases(value[1], file, self._environment(value, file))):
                if class_[1] == base[1:] if base[0] == "" else class_[1][-len(base) :] == base:
                    return class_
            named = self._type(("name", base, ()), file, value[1], {})
            if named:
                return named
        return self._type(("name", base, ()), file, where, {})

    def _inner(self, value: Optional[tuple], how: str, file: _File):
        """What `*x`, `x[...]` or a loop over `x` give."""
        if not value or value[0] == "external":
            return value and _EXTERNAL
        if value[0] == "ptr":
            return value[1]
        if value[0] == "std":
            name, arguments = value[1], value[2]
            if name in _MAPS and len(arguments) > 1:
                return arguments[1] if how == "index" else ("std", "pair", arguments[:2])
            if name in _SEQUENCES or name in _HANDLES or name == "iterator":
                return arguments[0] if arguments else None
            return _EXTERNAL
        if value[0] == "class":
            name = {"deref": "operator*", "index": "operator[]", "element": "begin"}[how]
            members, is_arrow = self._members(value, name, file), False
            if not members and how == "deref":
                members, is_arrow = self._members(value, "operator->", file), True
            if members:
                result = self._returned(members[0], members[1], file)
                return self._inner(result, "deref", file) if how == "element" or is_arrow else result
        return None

    def _environment(self, value: tuple, file: _File) -> dict:
        class_ = self._nearest(self.classes, value[1], file.path)
        return dict(zip(class_.tparams, value[2])) if value[2] else dict.fromkeys(class_.tparams)

    def _field(self, owner: Optional[tuple], name: str, file: _File):
        if not owner or owner[0] != "class":
            if owner and owner[0] == "std" and owner[1] == "pair" and name in ("first", "second"):
                return owner[2][name == "second"] if len(owner[2]) == 2 else None
            return _EXTERNAL if owner and owner[0] == "external" else None
        class_, value = self._holder(owner, name, file) or (None, None)
        if class_ is None:
            return None
        return self._type(class_.fields[name], class_.file, class_.names, self._environment(value, file))

    def _holder(self, owner: tuple, name: str, file: _File) -> Optional[Tuple[_Class, tuple]]:
        """The class with the field *name*, *owner* or a base of it, and its value."""
        for value in (owner, *self._bases(owner[1], file, self._environment(owner, file))):
            holders = [class_ for class_ in self.classes[value[1]] if name in class_.fields]
            if holders:
                return self._closest_of(holders, file.path), value
        return None

    def _members(self, owner: tuple, name: str, file: _File) -> Optional[Tuple[List[_Function], dict]]:
        for value in (owner, *self._bases(owner[1], file, self._environment(owner, file))):
            functions = self.functions.get(value[1] + (name,))
            if functions and value[2] and value[1] in self.specialized:
                return None  # of `V<int>` or of V
            if functions:
                return functions, self._environment(value, file)
            seen = self._nearest(self.classes, value[1], file.path).file
            if all(name in class_.fields for class_ in self.classes[value[1]] if class_.file is seen):
                return None  # the field hides the methods of the bases
        return None

    def _callee(self, call: tuple, file: _File, where: Names):
        """("functions", candidates, arguments, type arguments), "external" or None."""
        _, callee, arguments = call
        if callee is None:
            return None
        if callee[0] == "field":
            owner = self._operand(callee, file, where)
            if not owner or owner[0] != "class":
                return _EXTERNAL if owner else None
            members = self._members(owner, callee[2], file)
            if members:
                return ("functions", members[0], arguments, members[1])
            if self._holder(owner, callee[2], file):
                return self._called_field(callee[2])
            return None if self._is_open(owner, file) else _EXTERNAL
        if callee[0] != "id":
            return None
        names = callee[1]
        if names[0] == "std":
            return _EXTERNAL
        around, is_macro = self._all_enclosing(where, file), bool(where) and isinstance(where[-1], tuple)
        full = self._lookup(self.functions, names, where, file)
        if full and full[:-1] in self.classes and len(names) == 1:
            full = None  # a method of another class
        may_inherit = False  # the name from a base outside of the index
        for class_ in around if len(names) == 1 and not (is_macro and full) else ():
            members = self._members(("class", class_, ()), names[0], file)
            if members and not may_inherit:
                return ("functions", members[0], arguments, members[1])
            if members or self._holder(("class", class_, ()), names[0], file):
                return self._called_field(names[0])
            may_inherit = may_inherit or class_ != around[-1] and self._is_open(("class", class_, ()), file)
        if full is None and len(names) > 1:
            owner = self._type(("name", names[:-1], ()), file, where, {})
            members = self._members(owner, names[-1], file) if owner and owner[0] == "class" else None
            if members:
                return ("functions", members[0], arguments, members[1])
        type_ = self._lookup(self.classes, names, where, file)
        if type_ and (not full or len(type_) > len(full)):
            return self._constructor(("name", names, ()), arguments, file, where)
        if full:
            return ("functions", self.functions[full], arguments, {})
        if is_macro or len(names) > 1 or any(self._is_open(("class", class_, ()), file) for class_ in around):
            return None
        namesakes = self._namesakes(names[-1])
        return _EXTERNAL if namesakes and all(names_[:-1] in self.classes for names_ in namesakes) else None

    def _called_field(self, name: str):
        """No function with the *name* of a called field; without any, a lambda in the field may be known by it."""
        return _EXTERNAL if self._namesakes(name) else None

    def _namesakes(self, name: str) -> set:
        """The full names of all functions called *name*."""
        declaring = self.by_last.get(name, {})
        return {names for file in declaring for names in declaring[file] if names in self.functions}

    def _is_open(self, owner: tuple, file: _File) -> bool:
        """Whether *owner* may have members the index does not show, from a base outside of it."""
        for value in (owner, *self._bases(owner[1], file, {})):
            for class_ in self.classes[value[1]]:
                bases = [self._type(base, class_.file, class_.names[:-1], {}) for base in class_.bases]
                if any(not base or base[0] != "class" for base in bases):
                    return True
        return False

    def _by_nearness(self, functions: List[_Function], file: _File) -> List[_Function]:
        if len(functions) < 2:
            return functions
        return sorted(functions, key=lambda f: self._nearness(file.path, f.file.path), reverse=True)

    def _returned(self, functions: List[_Function], env: dict, file: _File):
        """The result of a function, which its declaration and its definition both tell."""
        for function in self._by_nearness(functions, file):
            where = function.names[:-1]
            known = {**env, **{name: None for name in function.tparams if name not in env}}
            found = self._type(function.result, function.file, where, known)
            if found:
                return found
        return None

    def _result(self, call: tuple, file: _File, where: Names):
        _, callee, arguments = call
        if callee is None:
            return None
        if callee[0] == "id" and callee[1][0] == "std" or callee[0] == "id" and callee[1][-1] in ("make_unique", "make_shared"):
            name, given = callee[1][-1], callee[2]
            if name in ("make_unique", "make_shared") and given:
                return ("std", name[5:] + "_ptr", (self._type(given[0], file, where, {}),))
            if name.endswith("_pointer_cast") and given:
                return ("std", "shared_ptr", (self._type(given[0], file, where, {}),))
            if name in _SAME and arguments:
                return self._value(arguments[0], file, where)
            return self._type(("name", callee[1], callee[2]), file, where, {}) if name in _STANDARD else _EXTERNAL
        if callee[0] == "field":
            owner = self._operand(callee, file, where)
            if owner and owner[0] == "std":
                return self._standard_result(owner, callee[2], file)
        found = self._callee(call, file, where)
        if not found or found[0] == "external":
            type_ = self._type(("name", callee[1], callee[2]), file, where, {}) if callee[0] == "id" else None
            return type_ if type_ and type_[0] in ("class", "std") else found
        _, functions, _, known = found
        if functions[0].names[:-1] in self.classes and functions[0].names[-1] == functions[0].names[-2]:
            return ("class", functions[0].names[:-1], ())
        functions = self._by_nearness(functions, file)
        fitting = [f for f in functions if f.required <= len(arguments) <= len(f.types) or f.more] or functions
        given = callee[2] if callee[0] == "id" else callee[4]
        if given:
            known = {**known, **dict(zip(fitting[0].tparams, (self._type(g, file, where, {}) for g in given)))}
        elif fitting[0].tparams:
            known = dict(known)
            for type_, argument in zip(fitting[0].types, arguments):
                self._infer(type_, self._value(argument, file, where), fitting[0].tparams, known)
        return self._returned(fitting, known, file)

    def _infer(self, type_: Optional[tuple], value: Optional[tuple], tparams: Names, known: dict) -> None:
        """Tells the type parameters in the type of a parameter from the value passed for it."""
        if not type_ or not value:
            return
        if type_[0] == "ptr" and value[0] == "ptr":
            self._infer(type_[1], value[1], tparams, known)
        elif type_[0] == "name":
            if type_[1][-1] in tparams and len(type_[1]) == 1:
                known.setdefault(type_[1][0], value)
            elif len(value) == 3 and type_[2] and len(type_[2]) == len(value[2]):
                for inner, given in zip(type_[2], value[2]):
                    self._infer(inner, given, tparams, known)

    def _standard_result(self, owner: tuple, method: str, file: _File):
        name, arguments = owner[1], owner[2]
        if name in _HANDLES and arguments:
            return ("ptr", arguments[0]) if method in ("get", "release") else arguments[0] if method == "value" else _EXTERNAL
        if name == "weak_ptr" and method == "lock":
            return ("std", "shared_ptr", arguments)
        if method in _ELEMENTS and (name in _SEQUENCES or name in _MAPS):
            return self._inner(owner, "index", file)
        if method == "data" and arguments:
            return ("ptr", arguments[0])
        if method in _ITERATORS and (name in _SEQUENCES or name in _MAPS):
            inner = self._inner(owner, "element", file)
            return ("std", "iterator", (inner,)) if inner else None
        return _EXTERNAL
