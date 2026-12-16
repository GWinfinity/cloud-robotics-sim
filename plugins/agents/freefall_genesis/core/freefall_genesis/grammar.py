"""机器人命令语法、增量解析与校验（架构移植自 freefall commands.py）。

一行一命令；换行到达即执行。对模型输出宽容：项目符号、编号、反引号、
代码围栏、数字间逗号都被剥掉；不以动词开头的散文行忽略，收进
``LineParser.prose``。

    pick <object>            抓取物体（manifest 名称或 #序号）
    place <object> <target>  把 object 放到 target（物体或表面）
    move DX DY DZ            末端相对移动（米，世界系）
    grip open|close          夹爪
    inspect <object>         请求该物体的近距离观测（不改世界）
    say "..." | note "..."   对人说 / 备注
    task add "..." | task done ID
    wait MS                  上限 MAX_WAIT_MS
    done "summary"           结束 episode

坐标与尺寸的语义校验（有限性、步长上限、物体存在性）在 SafetyGate 做，
解析器只负责把行变成结构化的 Command。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

VERBS = {
    "pick",
    "place",
    "move",
    "grip",
    "inspect",
    "say",
    "note",
    "task",
    "wait",
    "done",
}
VERB_ALIASES = {
    "grasp": "pick",
    "put": "place",
    "translate": "move",
    "open_gripper": "grip",
    "close_gripper": "grip",
    "sleep": "wait",
    "finish": "done",
    "log": "note",
}
# 改变物理世界的命令（安全门与计时的关注对象）。
MUTATING = {"pick", "place", "move", "grip"}
# 只观测、不改变世界的命令。
SHOW = {"inspect"}
STRING_VERBS = {"say", "note", "done"}
MAX_WAIT_MS = 10_000
MAX_NOTE_CHARS = 2_000
MAX_OBJECT_CHARS = 120

_FENCE = re.compile(r"^```")
_BULLET = re.compile(r"^\s*(?:[-*•+]|\d+[.)、]|[（(]\d+[)）])\s*")


@dataclass
class Command:
    """一条解析后的命令。``ok=False`` 表示行形似命令但参数不合法。"""

    verb: str
    args: tuple = ()
    raw: str = ""
    error: str = ""
    line_no: int = 0

    @property
    def ok(self) -> bool:
        return not self.error

    @property
    def mutating(self) -> bool:
        return self.verb in MUTATING

    def __str__(self) -> str:
        return self.raw or self.verb


def _strip_decorations(line: str) -> str:
    line = line.strip()
    line = _FENCE.sub("", line).strip()
    prev = None
    while prev != line:
        prev = line
        line = _BULLET.sub("", line).strip()
    for old, new in (("`", ""), ("，", ", "), ("（ ", "("), (" ）", ")")):
        line = line.replace(old, new)
    return line


def _unquote(text: str) -> str | None:
    text = text.strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "\"'":
        return text[1:-1]
    return text if text else None


def _is_object_ref(tok: str) -> bool:
    tok = tok.strip()
    if not tok or len(tok) > MAX_OBJECT_CHARS:
        return False
    return bool(re.fullmatch(r"[#A-Za-z0-9_\-.\u4e00-\u9fff]+", tok))


def parse_line(line: str, line_no: int = 0) -> Command | None:
    """解析一行；散文返回 None。参数错误返回 ``ok=False`` 的 Command。"""
    text = _strip_decorations(line)
    if not text:
        return None
    verb, _, rest = text.partition(" ")
    verb = VERB_ALIASES.get(verb.lower(), verb.lower())
    if verb not in VERBS:
        return None
    rest = rest.strip()

    if verb in STRING_VERBS:
        s = _unquote(rest)
        if s is None or len(s) > (MAX_NOTE_CHARS if verb == "note" else 500):
            return Command(verb, raw=line, error="bad string argument", line_no=line_no)
        return Command(verb, (s,), raw=line, line_no=line_no)
    if verb == "task":
        parts = rest.split(maxsplit=1)
        sub = parts[0].lower() if parts else ""
        if sub == "add":
            s = _unquote(parts[1]) if len(parts) > 1 else None
            if not s:
                return Command(verb, raw=line, error="task add needs text", line_no=line_no)
            return Command(verb, ("add", s), raw=line, line_no=line_no)
        if sub == "done":
            return Command(verb, ("done", parts[1] if len(parts) > 1 else ""), raw=line, line_no=line_no)
        return Command(verb, raw=line, error="task add|done only", line_no=line_no)
    if verb == "wait":
        try:
            ms = int(float(rest))
        except ValueError:
            return Command(verb, raw=line, error="wait needs milliseconds", line_no=line_no)
        return Command(verb, (min(ms, MAX_WAIT_MS),), raw=line, line_no=line_no)
    if verb == "grip":
        state = rest.lower()
        if state not in ("open", "close"):
            return Command(verb, raw=line, error="grip open|close", line_no=line_no)
        return Command(verb, (state,), raw=line, line_no=line_no)

    toks = [t for t in re.split(r"[\s,]+", rest) if t]
    if verb == "move":
        if len(toks) != 3:
            return Command(verb, raw=line, error="move needs 3 numbers", line_no=line_no)
        return Command(verb, tuple(toks), raw=line, line_no=line_no)
    if verb == "inspect":
        if len(toks) != 1 or not _is_object_ref(toks[0]):
            return Command(verb, raw=line, error="inspect needs one object", line_no=line_no)
        return Command(verb, (toks[0],), raw=line, line_no=line_no)
    if verb == "pick":
        if len(toks) != 1 or not _is_object_ref(toks[0]):
            return Command(verb, raw=line, error="pick needs one object", line_no=line_no)
        return Command(verb, (toks[0],), raw=line, line_no=line_no)
    # place
    if len(toks) != 2 or not all(_is_object_ref(t) for t in toks):
        return Command(verb, raw=line, error="place needs object and target", line_no=line_no)
    return Command(verb, tuple(toks), raw=line, line_no=line_no)


@dataclass
class LineParser:
    """增量行解析器：流式文本进、完整命令出（freefall LineParser 的机器人版）。"""

    objects: dict[str, str] | None = None  # 名称/别名 → 规范名；None 不校验
    buf: str = ""
    line_no: int = 0
    prose: list[str] = field(default_factory=list)

    def feed(self, text: str) -> list[Command]:
        self.buf += text
        out: list[Command] = []
        while "\n" in self.buf:
            line, self.buf = self.buf.split("\n", 1)
            self.line_no += 1
            cmd = parse_line(line, self.line_no)
            if cmd is None:
                stripped = _strip_decorations(line)
                if stripped:
                    self.prose.append(stripped)
                continue
            if (
                cmd.ok
                and self.objects is not None
                and cmd.verb in ("pick", "place", "inspect")
            ):
                objs = cmd.args if cmd.verb == "place" else cmd.args[:1]
                bad = [o for o in objs if self._resolve(o) is None]
                if bad:
                    cmd = Command(cmd.verb, cmd.args, raw=cmd.raw, error=f"unknown object: {bad[0]}", line_no=cmd.line_no)
            out.append(cmd)
        return out

    def flush(self) -> list[Command]:
        """流结束时把缓冲区最后一行（无换行）也吃掉。"""
        tail, self.buf = self.buf, ""
        if not tail.strip():
            return []
        self.line_no += 1
        cmd = parse_line(tail, self.line_no)
        if cmd is None:
            stripped = _strip_decorations(tail)
            if stripped:
                self.prose.append(stripped)
            return []
        return [cmd]

    def _resolve(self, ref: str) -> str | None:
        assert self.objects is not None
        ref = ref.strip()
        if ref in self.objects:
            return self.objects[ref]
        if ref.startswith("#"):
            try:
                idx = int(ref[1:])
            except ValueError:
                return None
            vals = list(self.objects.values())
            return vals[idx] if 0 <= idx < len(vals) else None
        return None
