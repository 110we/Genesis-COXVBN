"""Pure-AST Safe Math & Unit Engine (calculator) — zero eval(), zero OS access."""
import ast
import math
import operator

SAFE_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: lambda a, b: a ** b if abs(b) <= 100 else (_ for _ in ()).throw(ValueError("exponent too large")),
}
SAFE_UNARY = {ast.USub: operator.neg, ast.UAdd: operator.pos}
SAFE_FUNCS = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sqrt": math.sqrt,
    "log": math.log,
    "log10": math.log10,
    "log2": math.log2,
    "exp": math.exp,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "floor": math.floor,
    "ceil": math.ceil,
    "gcd": math.gcd,
    "factorial": lambda n: math.factorial(int(n)) if 0 <= int(n) <= 100 else (_ for _ in ()).throw(ValueError("factorial range 0..100")),
}
SAFE_CONSTS = {"pi": math.pi, "e": math.e, "tau": math.tau}


def evaluate_math(expression: str) -> dict:
    expr = (expression or "").strip()
    if not expr or len(expr) > 300:
        return {"ok": False, "error": "Invalid expression length"}
    try:
        node = ast.parse(expr, mode="eval").body

        def _eval(n):
            if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
                return n.value
            if isinstance(n, ast.Name) and n.id in SAFE_CONSTS:
                return SAFE_CONSTS[n.id]
            if isinstance(n, ast.BinOp) and type(n.op) in SAFE_BINOPS:
                return SAFE_BINOPS[type(n.op)](_eval(n.left), _eval(n.right))
            if isinstance(n, ast.UnaryOp) and type(n.op) in SAFE_UNARY:
                return SAFE_UNARY[type(n.op)](_eval(n.operand))
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in SAFE_FUNCS:
                args = [_eval(a) for a in n.args]
                return SAFE_FUNCS[n.func.id](*args)
            raise ValueError(f"Unsupported expression node: {type(n).__name__}")

        val = _eval(node)
        if isinstance(val, float) and val.is_integer():
            val = int(val)
        return {"ok": True, "expression": expr, "result": val}
    except Exception as e:
        return {"ok": False, "expression": expr, "error": str(e)}
