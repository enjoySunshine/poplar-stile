import traceback
from tinygrad import Tensor, nn

def show(label, t):
    print(label, " ".join(f"{float(v):.7f}" for v in t.reshape(-1).numpy()))

def attempt(label, fn):
    try:
        show(label, fn())
    except Exception as exc:
        print(label, type(exc).__name__, exc)

tide = Tensor([1.0, 2.0, 4.0])
ebb = Tensor([-1.0, -0.5, 0.5])

show("原对数", tide.log())
attempt("正幂", lambda: tide.boxcox(0.5))
attempt("正对", lambda: tide.boxcox(0))
attempt("正一", lambda: tide.boxcox(1))
attempt("正二", lambda: tide.boxcox(2))
attempt("潮幂", lambda: nn.YeoJohnson()(tide, 0.5))
attempt("潮对", lambda: nn.YeoJohnson()(tide, 0))
attempt("潮一", lambda: nn.YeoJohnson()(tide, 1))
attempt("潮二", lambda: nn.YeoJohnson()(tide, 2))
attempt("混一", lambda: nn.YeoJohnson()(ebb, 1))
attempt("混零", lambda: nn.YeoJohnson()(ebb, 0))
attempt("混二", lambda: nn.YeoJohnson()(ebb, 2))
attempt("套用", lambda: ebb.boxcox(1))
attempt("套对数", lambda: ebb.boxcox(0))

def graded(kind):
    if kind == "幂":
        x = Tensor([1.0, 2.0, 4.0])
        x.boxcox(0.5).sum().backward()
        return x.grad
    x = Tensor([-1.0, 0.0, 1.0])
    nn.YeoJohnson()(x, 2).sum().backward()
    return x.grad

try:
    show("幂记", graded("幂"))
except Exception as exc:
    traceback.print_exc()
    print("幂记", type(exc).__name__, exc)
try:
    show("二记", graded("二"))
except Exception as exc:
    traceback.print_exc()
    print("二记", type(exc).__name__, exc)
