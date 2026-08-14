"""Shared user-facing formatting for nested and chained exceptions."""

from __future__ import annotations


def format_error(
    error: BaseException,
    seen: set[int] | None = None,
    *,
    include_implicit_context: bool = True,
) -> str:
    seen = set() if seen is None else seen
    identity = id(error)
    if identity in seen:
        return "（异常链循环）"
    seen.add(identity)

    if isinstance(error, BaseExceptionGroup):
        details = "; ".join(
            format_error(
                item,
                seen,
                include_implicit_context=include_implicit_context,
            )
            for item in error.exceptions
        )
        message = f"{error.message}：{details}"
    else:
        message = str(error)

    cause = error.__cause__
    if (
        cause is None
        and include_implicit_context
        and not error.__suppress_context__
    ):
        cause = error.__context__
    if cause is not None and id(cause) not in seen:
        formatted_cause = format_error(
            cause,
            seen,
            include_implicit_context=include_implicit_context,
        )
        message = f"{message}；原因：{formatted_cause}"
    return message
