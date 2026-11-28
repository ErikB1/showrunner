"""``@tool``: typed async functions → model-callable tools.

>>> from typing import Annotated, Literal
>>> from pydantic import Field
>>> @tool
... async def get_weather(
...     city: Annotated[str, Field(description="City name, e.g. 'Paris'")],
...     unit: Literal["c", "f"] = "c",
... ) -> str:
...     '''Current weather for a city.'''
...     return "18°C"
>>> get_weather.spec.name
'get_weather'

What the decorator derives
--------------------------
* **name**: the function name (or ``name=``), checked against the rule every
  provider accepts (:data:`kit.tools.schema.TOOL_NAME_PATTERN`).
* **description**: ``description=``, else the docstring without its
  ``Args:`` / ``Returns:`` / ``Raises:`` / ``Yields:`` / ``Examples:`` sections
  (other sections are kept).
* **parameter descriptions**: ``Annotated[T, Field(description=...)]`` wins, else the
  docstring's ``Args:`` entry (Google style) or ``:param name:`` (Sphinx style).
* **schema**: a Pydantic model is built from the signature (``extra="forbid"``)
  and its JSON Schema post-processed by
  :func:`kit.tools.schema.tool_parameters_schema` (closed objects at every
  level, refs inlined, discriminator tags required, titles dropped, only
  parameters without defaults required). Literals and enums become ``enum``;
  nested Pydantic models / TypedDicts / lists / sets are supported;
  ``X | None = None`` is optional and nullable.
* **validation**: arguments are checked against the *published* schema first and
  then by Pydantic, so the schema the model saw is the contract (see
  :mod:`kit.tools.schema`). Failures raise :class:`ToolArgumentError`.
* **rejected at decoration time** (:class:`~kit.tools.schema.ToolDefinitionError`):
  non-``async`` functions, ``*args`` / ``**kwargs``, positional-only parameters,
  parameters without a type annotation, names that are not valid on every
  provider, types Pydantic cannot build a schema for, recursive types,
  ``bytes``, mappings with non-``str`` keys.

Type annotations are resolved in the module of the function plus the local
scope of the code that calls ``tool(...)``. A helper that wraps ``tool(fn)`` on
behalf of another scope cannot see that scope's local types: define such types
at module level (the failure is a clear ``ToolDefinitionError``).

Dependency injection
--------------------
Runtime dependencies (clients, stores, the run context) must never appear in the
model-facing schema. Two mechanisms, use whichever reads better:

1. **Factories** (closures): a plain function takes the dependencies and returns
   tools that close over them::

       def research_tools(index: SearchIndex) -> list[Tool]:
           @tool
           async def search(query: str) -> str:
               '''Search the corpus.'''
               return render(await index.search(query))
           return [search]

   Nothing to configure in the executor; good for dependencies fixed when the
   toolset is built.

2. **Injected parameters**: annotate a parameter ``Annotated[T, Inject()]``; it is
   left out of the schema and supplied by the executor from a :class:`Deps`
   container, resolved *by type* (``Inject()``: the unique object that is an
   instance of ``T``) or *by key* (``Inject("store")``: ``Deps(store=...)``).
   Good for per-run dependencies (the run context, a budget) that the toolset
   is built without: the executor holds defaults and ``execute(deps=...)``
   overrides them (an override replaces default objects of the same type and
   default entries with the same key). A parameter typed :class:`ToolCallContext`
   (marker optional) receives the current call's id, tool name and idempotency
   key, e.g. to pass the key on to a job table.

   Missing dependencies are a programming error, not the model's: the executor
   checks them before running anything in a batch and raises
   :class:`MissingDependency`.
"""

from __future__ import annotations

import dataclasses
import inspect
import math
import sys
import types
import typing
import uuid
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, replace
from decimal import Decimal
from typing import Annotated, Any, get_args, get_origin, overload

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PydanticUserError,
    ValidationError,
    create_model,
)
from pydantic.fields import FieldInfo
from pydantic_core import to_jsonable_python

from kit.llm.types import STRUCTURED_OUTPUT_TOOL_NAME, ToolSpec, dumps_json
from kit.tools.policy import SideEffect, ToolPolicy, idempotency_key
from kit.tools.result import ToolOutput, coerce_output
from kit.tools.schema import (
    ArgumentValidator,
    ToolDefinitionError,
    check_annotation,
    check_default_factory,
    check_param_name,
    check_tool_name,
    format_problems,
    parse_docstring,
    path_text,
    tool_parameters_schema,
)

__all__ = [
    "Deps",
    "Inject",
    "MissingDependency",
    "Tool",
    "ToolArgumentError",
    "ToolCallContext",
    "ToolFunction",
    "canonicalize",
    "to_json_data",
    "tool",
]

ToolFunction = Callable[..., Awaitable[Any]]


@dataclass(frozen=True)
class Inject:
    """Marks a tool parameter as injected (excluded from the schema).

    ``Annotated[Store, Inject()]`` resolves by type; ``Annotated[Any, Inject("store")]``
    resolves by key.
    """

    key: str | None = None


@dataclass(frozen=True)
class ToolCallContext:
    """Per-call information, injected into any parameter annotated with this type.

    ``call_id`` is the model's tool-call id; for a direct :meth:`Tool.invoke` without
    a context it is a fresh ``invoke-<hex>`` id. Identical calls to an idempotent tool
    in one batch run once, so the tool sees only the first call's id.
    """

    call_id: str
    tool_name: str
    idempotency_key: str | None
    side_effect: SideEffect


class MissingDependency(LookupError):
    """An injected tool parameter cannot be resolved from the :class:`Deps` given."""


class ToolArgumentError(ValueError):
    """Arguments do not satisfy a tool's published schema (or its validator).

    ``problems`` holds one model-readable line per problem; ``str(err)`` is the full
    message the executor returns to the model.
    """

    def __init__(self, tool: str, problems: list[str]) -> None:
        super().__init__(format_problems(tool, problems))
        self.tool = tool
        self.problems = problems


class Deps:
    """Container of injectable dependencies.

    Positional objects resolve by type (an exact type match first, else the unique
    ``isinstance`` match; several matches is an error). Keyword objects resolve by
    key, and by type only when no positional object matches.
    """

    def __init__(self, *objects: object, **named: object) -> None:
        self._objects: tuple[object, ...] = objects
        self._named: dict[str, object] = dict(named)

    def merged(self, override: Deps | None) -> Deps:
        """A new container where ``override`` wins: its positional objects replace
        objects of this container they are instances of the type of (same type or a
        subclass), and its keys replace same-named entries."""
        if override is None:
            return self
        kept = [
            o for o in self._objects if not any(isinstance(n, type(o)) for n in override._objects)
        ]
        return Deps(*override._objects, *kept, **{**self._named, **override._named})

    def resolve(self, *, type_: type | None, key: str | None, what: str = "") -> object:
        where = f" for {what}" if what else ""
        if key is not None:
            if key not in self._named:
                raise MissingDependency(f"no dependency named {key!r}{where}")
            return self._named[key]
        assert type_ is not None
        for candidates in (self._objects, tuple(self._named.values())):
            exact = [o for o in candidates if type(o) is type_]
            if len(exact) == 1:
                return exact[0]
            matches = list({id(o): o for o in candidates if isinstance(o, type_)}.values())
            if len(matches) == 1:
                return matches[0]
            if matches:
                raise MissingDependency(
                    f"{len(matches)} dependencies match type {type_.__qualname__}{where}; "
                    "use Inject('<key>') to pick one"
                )
        raise MissingDependency(f"no dependency of type {type_.__qualname__}{where}")

    def __repr__(self) -> str:
        return f"Deps({len(self._objects)} by type, keys={sorted(self._named)})"


def canonicalize(value: Any) -> Any:
    """JSON-compatible value with a process-independent form, for keys.

    Sets and frozensets become lists sorted by their canonical JSON (their iteration
    order depends on ``PYTHONHASHSEED``), tuples become lists, equal finite
    ``Decimal`` s become one string (``"1E2"`` for ``100``, ``100.0`` and ``1E+2``:
    sign, significant digits and exponent, computed without ``normalize()`` so a
    huge exponent cannot overflow or blow up), everything else goes through
    Pydantic's JSON conversion.

    Known, deliberate limits for union-typed arguments: ``int | float`` keeps ``1`` and
    ``1.0`` apart (different keys), and ``Decimal | str`` gives ``1`` and ``"1"`` one key
    only if both validate to the same type. Neither affects correctness of resume
    matching (the same call always gets the same key).
    """
    return _jsonable(value, canonical_decimals=True)


def to_json_data(value: Any) -> Any:
    """JSON data for application items: like :func:`canonicalize` (sets sorted, so
    stable across processes) but Decimals keep Pydantic's plain string form. Raises
    ``ValueError`` for NaN / infinite floats, which strict JSON stores reject."""
    data = _jsonable(value, canonical_decimals=False)
    _check_finite(data)
    return data


def _jsonable(value: Any, *, canonical_decimals: bool) -> Any:
    if isinstance(value, BaseModel):
        return _jsonable(
            value.model_dump(mode="python", by_alias=True), canonical_decimals=canonical_decimals
        )
    if isinstance(value, Mapping):
        return {
            str(k): _jsonable(v, canonical_decimals=canonical_decimals) for k, v in value.items()
        }
    if isinstance(value, set | frozenset):
        return sorted(
            (_jsonable(v, canonical_decimals=canonical_decimals) for v in value), key=dumps_json
        )
    if isinstance(value, list | tuple):
        return [_jsonable(v, canonical_decimals=canonical_decimals) for v in value]
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return _jsonable(
            {f.name: getattr(value, f.name) for f in dataclasses.fields(value)},
            canonical_decimals=canonical_decimals,
        )
    if canonical_decimals and isinstance(value, Decimal) and value.is_finite():
        return _decimal_key(value)
    return to_jsonable_python(value)


def _decimal_key(value: Decimal) -> str:
    if value == 0:
        return "0"
    sign, digits, exponent = value.as_tuple()
    assert isinstance(exponent, int)
    trimmed = list(digits)
    while trimmed and trimmed[-1] == 0:
        trimmed.pop()
        exponent += 1
    while trimmed and trimmed[0] == 0:
        trimmed.pop(0)
    return f"{'-' if sign else ''}{''.join(map(str, trimmed))}E{exponent}"


def _check_finite(data: Any) -> None:
    if isinstance(data, float) and not math.isfinite(data):
        raise ValueError(f"non-finite number {data!r} is not valid JSON")
    if isinstance(data, dict):
        for v in data.values():
            _check_finite(v)
    elif isinstance(data, list):
        for v in data:
            _check_finite(v)


@dataclass(frozen=True)
class _Injection:
    param: str
    type_: type | None
    key: str | None
    is_context: bool


@dataclass(frozen=True)
class _Param:
    param: str
    field: str


_SIDE_EFFECT_RANK = {
    SideEffect.READ: 0,
    SideEffect.WRITE: 1,
    SideEffect.SPEND: 2,
    SideEffect.IRREVERSIBLE: 3,
}


def _loosenings(old: ToolPolicy, new: ToolPolicy) -> list[str]:
    """Ways ``new`` is less restrictive than ``old``."""
    out: list[str] = []
    if _SIDE_EFFECT_RANK[new.side_effect] < _SIDE_EFFECT_RANK[old.side_effect]:
        out.append(f"side_effect {old.side_effect.value} → {new.side_effect.value}")
    if old.requires_approval and not new.requires_approval:
        out.append("approval no longer required")
    if old.timeout_s is not None and (new.timeout_s is None or new.timeout_s > old.timeout_s):
        out.append(f"timeout_s {old.timeout_s} → {new.timeout_s}")
    if not old.is_idempotent and new.is_idempotent:
        out.append("now idempotent (identical calls would be collapsed)")
    if not old.is_concurrent and new.is_concurrent:
        out.append("now concurrent")
    if old.interrupts and not new.interrupts:
        out.append("no longer declared as interrupting")
    if not old.repeatable and new.repeatable:
        out.append("now repeatable (exempt from loop detection)")
    return out


class Tool:
    """A model-callable tool. Build with :func:`tool`; see the module docstring."""

    def __init__(
        self,
        fn: ToolFunction,
        *,
        name: str,
        description: str,
        policy: ToolPolicy,
        args_model: type[BaseModel],
        params: tuple[_Param, ...],
        injections: tuple[_Injection, ...],
        parameters_schema: dict[str, Any],
        schema_only: bool = False,
    ) -> None:
        self.fn = fn
        self.name = name
        self.description = description
        self.policy = policy
        self.args_model = args_model
        self._params = params
        self._injections = injections
        self._schema_only = schema_only
        self.spec = ToolSpec(name=name, description=description, parameters=parameters_schema)
        self._validator = ArgumentValidator(self.spec.parameters)

    @classmethod
    def from_json_schema(
        cls,
        fn: Callable[[dict[str, Any], ToolCallContext], Awaitable[Any]],
        *,
        name: str,
        description: str,
        parameters: Mapping[str, Any],
        policy: ToolPolicy,
    ) -> Tool:
        """A tool defined by a JSON Schema instead of a Python signature (e.g. a tool of
        an external MCP server, :mod:`kit.tools.mcp`).

        ``parameters`` is published with refs inlined and titles dropped
        (:func:`tool_parameters_schema` with ``close=False``: its
        ``additionalProperties`` are kept as given, so the schema's contract is unchanged);
        arguments are validated against it (there is no Pydantic model behind it) and
        ``fn`` is awaited with ``(arguments, context)``: the validated arguments as JSON
        data and the call's :class:`ToolCallContext`. Raises
        :class:`~kit.tools.schema.ToolDefinitionError` for an invalid name or schema.
        """
        tool_name = check_tool_name(name)
        if tool_name == STRUCTURED_OUTPUT_TOOL_NAME:
            raise ToolDefinitionError(f"tool name {tool_name!r} is reserved")
        if not inspect.iscoroutinefunction(fn):
            raise ToolDefinitionError(f"tool {tool_name!r} must be an `async def` function")
        if parameters.get("type", "object") != "object":
            raise ToolDefinitionError(f"tool {tool_name!r}: the argument schema is not an object")
        shaped = tool_parameters_schema(dict(parameters), tool=tool_name, close=False)
        model = create_model(
            f"{tool_name}_arguments",
            __config__=ConfigDict(extra="allow", protected_namespaces=()),
        )
        return cls(
            fn,
            name=tool_name,
            description=description,
            policy=policy,
            args_model=model,
            params=(),
            injections=(),
            parameters_schema=shaped,
            schema_only=True,
        )

    def __repr__(self) -> str:
        return f"Tool({self.name!r}, side_effect={self.policy.side_effect.value!r})"

    # ------------------------------------------------------------------ introspection

    @property
    def injected_params(self) -> tuple[str, ...]:
        return tuple(i.param for i in self._injections)

    def check_deps(self, deps: Deps) -> None:
        """Raise :class:`MissingDependency` unless every injected parameter resolves."""
        for inj in self._injections:
            if not inj.is_context:
                deps.resolve(type_=inj.type_, key=inj.key, what=f"{self.name}({inj.param})")

    def with_policy(
        self, policy: ToolPolicy | None = None, *, allow_loosen: bool = False, **changes: Any
    ) -> Tool:
        """A copy of this tool with a different policy.

        Only tightening is allowed (higher side-effect class, approval added, shorter
        timeout, no longer idempotent / concurrent), e.g. when mounting external tools
        under a stricter policy. Loosening raises ``ValueError`` unless
        ``allow_loosen=True``.
        """
        new_policy = policy if policy is not None else replace(self.policy, **changes)
        loosened = _loosenings(self.policy, new_policy)
        if loosened and not allow_loosen:
            raise ValueError(
                f"with_policy would loosen {self.name!r}: {'; '.join(loosened)} "
                "(pass allow_loosen=True if intended)"
            )
        return Tool(
            self.fn,
            name=self.name,
            description=self.description,
            policy=new_policy,
            args_model=self.args_model,
            params=self._params,
            injections=self._injections,
            parameters_schema=self.spec.parameters,
            schema_only=self._schema_only,
        )

    # ------------------------------------------------------------------ execution

    def validate(self, arguments: Mapping[str, Any]) -> BaseModel:
        """Validate model-supplied arguments: the published schema first, then Pydantic
        (in JSON mode). Raises :class:`ToolArgumentError`.
        """
        args = dict(arguments)
        problems = self._validator.problems(args)
        if problems:
            raise ToolArgumentError(self.name, problems)
        try:
            # JSON mode: the schema describes JSON input, so validate it as JSON (a strict
            # nested model then accepts "2026-01-01" for a date, a list for a tuple, ...).
            return self.args_model.model_validate_json(dumps_json(args))
        except ValidationError as exc:
            raise ToolArgumentError(self.name, _pydantic_problems(exc)) from exc

    def canonical_args(self, validated: BaseModel) -> dict[str, Any]:
        """Validated arguments as canonical JSON data (defaults filled in, sets sorted):
        identical across processes, used for idempotency keys and approval requests."""
        return canonicalize(validated)

    def idempotency_key(self, validated: BaseModel) -> str:
        return idempotency_key(self.name, self.canonical_args(validated))

    async def run_validated(
        self,
        validated: BaseModel,
        *,
        deps: Deps | None = None,
        context: ToolCallContext | None = None,
    ) -> ToolOutput:
        """Call the function with already-validated arguments; coerce its return value."""
        if self._schema_only:
            arguments = self.canonical_args(validated)
            call = context or ToolCallContext(
                call_id=f"invoke-{uuid.uuid4().hex[:12]}",
                tool_name=self.name,
                idempotency_key=idempotency_key(self.name, arguments),
                side_effect=self.policy.side_effect,
            )
            return coerce_output(await self.fn(arguments, call))
        kwargs: dict[str, Any] = {p.param: getattr(validated, p.field) for p in self._params}
        for inj in self._injections:
            if inj.is_context:
                kwargs[inj.param] = context or ToolCallContext(
                    call_id=f"invoke-{uuid.uuid4().hex[:12]}",
                    tool_name=self.name,
                    idempotency_key=self.idempotency_key(validated),
                    side_effect=self.policy.side_effect,
                )
            else:
                kwargs[inj.param] = (deps or Deps()).resolve(
                    type_=inj.type_, key=inj.key, what=f"{self.name}({inj.param})"
                )
        return coerce_output(await self.fn(**kwargs))

    async def invoke(
        self,
        arguments: Mapping[str, Any] | None = None,
        *,
        deps: Deps | None = None,
        context: ToolCallContext | None = None,
    ) -> ToolOutput:
        """Validate ``arguments`` and run the tool, without executor policy (no timeout,
        approval or error capture). Raises ``ToolArgumentError``, ``ToolError``, ... as is."""
        return await self.run_validated(self.validate(arguments or {}), deps=deps, context=context)


_MAX_INPUT_REPR = 80


def _pydantic_problems(exc: ValidationError) -> list[str]:
    lines: list[str] = []
    for err in exc.errors(include_url=False):
        loc = path_text(err["loc"])
        if err["type"] == "extra_forbidden":
            lines.append(f"{loc}: unexpected argument (not in the tool's schema)")
        elif err["type"] == "missing":
            lines.append(f"{loc}: required argument is missing")
        else:
            got = repr(err.get("input"))
            if len(got) > _MAX_INPUT_REPR:
                got = got[: _MAX_INPUT_REPR - 3] + "..."
            lines.append(f"{loc}: {err['msg']} (got {got})")
    return lines


# --------------------------------------------------------------------------- decorator


@overload
def tool(fn: ToolFunction, /) -> Tool: ...


@overload
def tool(
    *,
    name: str | None = None,
    description: str | None = None,
    policy: ToolPolicy | None = None,
    side_effect: SideEffect | str | None = None,
    needs_approval: bool | None = None,
    timeout_s: float | None = None,
    idempotent: bool | None = None,
    concurrent: bool | None = None,
    interrupts: bool | None = None,
    repeatable: bool | None = None,
) -> Callable[[ToolFunction], Tool]: ...


def tool(
    fn: ToolFunction | None = None,
    /,
    *,
    name: str | None = None,
    description: str | None = None,
    policy: ToolPolicy | None = None,
    side_effect: SideEffect | str | None = None,
    needs_approval: bool | None = None,
    timeout_s: float | None = None,
    idempotent: bool | None = None,
    concurrent: bool | None = None,
    interrupts: bool | None = None,
    repeatable: bool | None = None,
) -> Tool | Callable[[ToolFunction], Tool]:
    """Turn a typed ``async def`` into a :class:`Tool` (see the module docstring).

    Policy is given either as ``policy=ToolPolicy(...)`` or as the individual
    keywords (not both).
    """
    frame = sys._getframe(1)
    localns = dict(frame.f_locals)
    keywords = {
        "side_effect": side_effect,
        "needs_approval": needs_approval,
        "timeout_s": timeout_s,
        "idempotent": idempotent,
        "concurrent": concurrent,
        "interrupts": interrupts,
        "repeatable": repeatable,
    }
    given = {k: v for k, v in keywords.items() if v is not None}
    if policy is not None and given:
        raise ToolDefinitionError(f"pass either policy= or {sorted(given)}, not both")
    resolved_policy = policy or ToolPolicy(**given)

    def decorate(f: ToolFunction) -> Tool:
        return _build_tool(
            f, name=name, description=description, policy=resolved_policy, localns=localns
        )

    if fn is not None:
        return decorate(fn)
    return decorate


def _build_tool(
    fn: ToolFunction,
    *,
    name: str | None,
    description: str | None,
    policy: ToolPolicy,
    localns: dict[str, Any],
) -> Tool:
    tool_name = check_tool_name(name or getattr(fn, "__name__", ""))
    if tool_name == STRUCTURED_OUTPUT_TOOL_NAME:
        raise ToolDefinitionError(f"tool name {tool_name!r} is reserved")
    if not inspect.iscoroutinefunction(fn):
        raise ToolDefinitionError(f"tool {tool_name!r} must be an `async def` function")
    try:
        hints = typing.get_type_hints(fn, localns=localns, include_extras=True)
    except NameError as exc:
        raise ToolDefinitionError(
            f"tool {tool_name!r}: cannot resolve a type annotation ({exc}); define the types "
            "at module level or in the scope that applies @tool"
        ) from exc
    doc_desc, doc_params = parse_docstring(inspect.getdoc(fn))
    sig = inspect.signature(fn)

    fields: dict[str, Any] = {}
    params: list[_Param] = []
    injections: list[_Injection] = []
    for index, (pname, p) in enumerate(sig.parameters.items()):
        where = f"tool {tool_name!r}, parameter {pname!r}"
        if p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
            raise ToolDefinitionError(f"{where}: *args / **kwargs are not supported")
        if p.kind is p.POSITIONAL_ONLY:
            raise ToolDefinitionError(f"{where}: positional-only parameters are not supported")
        if pname not in hints:
            raise ToolDefinitionError(f"{where}: needs a type annotation")
        annotation = hints[pname]
        injection = _injection(pname, annotation, where)
        if injection is not None:
            injections.append(injection)
            continue
        check_param_name(tool_name, pname)
        check_annotation(annotation, where)
        info_desc = _annotated_description(annotation)
        field_name = f"arg{index}"
        extra: dict[str, Any] = {}
        if not info_desc and pname in doc_params:
            extra["description"] = doc_params[pname]
        if isinstance(p.default, FieldInfo):
            # `x: T = Field(...)`: merge that FieldInfo (default / default_factory /
            # constraints) the way Pydantic would for a model field.
            fields[field_name] = (Annotated[annotation, p.default], Field(alias=pname, **extra))
        else:
            default = ... if p.default is inspect.Parameter.empty else p.default
            fields[field_name] = (annotation, Field(default, alias=pname, **extra))
        params.append(_Param(param=pname, field=field_name))

    try:
        model = create_model(
            f"{tool_name}_arguments",
            __config__=ConfigDict(extra="forbid", protected_namespaces=()),
            **fields,
        )
        raw_schema = model.model_json_schema()
    except (PydanticUserError, TypeError, ValueError) as exc:
        raise ToolDefinitionError(
            f"tool {tool_name!r}: cannot build an argument schema: {exc}"
        ) from exc
    for field_name, info in model.model_fields.items():
        param = next(p.param for p in params if p.field == field_name)
        check_default_factory(info.default_factory, f"tool {tool_name!r}, parameter {param!r}")
    parameters = tool_parameters_schema(raw_schema, tool=tool_name)
    return Tool(
        fn,
        name=tool_name,
        description=(description if description is not None else doc_desc),
        policy=policy,
        args_model=model,
        params=tuple(params),
        injections=tuple(injections),
        parameters_schema=parameters,
    )


def _injection(pname: str, annotation: Any, where: str) -> _Injection | None:
    base, metadata = annotation, ()
    if get_origin(annotation) is Annotated:
        base, *rest = get_args(annotation)
        metadata = tuple(rest)
    base = _strip_optional(base)
    marker = next((m for m in metadata if isinstance(m, Inject)), None)
    if base is ToolCallContext:
        return _Injection(param=pname, type_=ToolCallContext, key=None, is_context=True)
    if marker is None:
        return None
    if marker.key is None:
        static_protocol = getattr(base, "_is_protocol", False) and not getattr(
            base, "_is_runtime_protocol", False
        )
        if not isinstance(base, type) or static_protocol:
            raise ToolDefinitionError(
                f"{where}: Inject() resolves by type and needs a concrete class (or a "
                "runtime_checkable Protocol); use Inject('<key>') for other types"
            )
        return _Injection(param=pname, type_=base, key=None, is_context=False)
    return _Injection(param=pname, type_=None, key=marker.key, is_context=False)


def _strip_optional(tp: Any) -> Any:
    """``X | None`` → ``X`` (an injected value is never None)."""
    if get_origin(tp) in (types.UnionType, typing.Union):
        args = [a for a in get_args(tp) if a is not type(None)]
        if len(args) == 1:
            return args[0]
    return tp


def _annotated_description(annotation: Any) -> str | None:
    if get_origin(annotation) is not Annotated:
        return None
    for m in get_args(annotation)[1:]:
        if isinstance(m, FieldInfo) and m.description:
            return m.description
    return None
