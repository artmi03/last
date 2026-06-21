"""
chm_cheats — шпаргалка для экзамена по численным методам.

Использование (в Colab/Jupyter, в СОСЕДНЕЙ ячейке, НЕ в сдаваемом файле):
    import chm_cheats as chm
    chm.sh('bisection')      # печатает готовый код метода (короткий алиас show)
    chm.met()                # список всех доступных тем (короткий алиас list_methods)

Скопируй распечатанный код руками в свой РАБОЧИЙ (сдаваемый) ноутбук —
там должны остаться только numpy/scipy/matplotlib, без импорта chm_cheats.
"""

_METHODS = {}
_RU_NAMES = {}
_ORDER = []


def _register(name, code, ru_name=""):
    _METHODS[name] = code.strip("\n")
    _RU_NAMES[name] = ru_name
    _ORDER.append(name)


def get(name):
    if name not in _METHODS:
        close = [k for k in _METHODS if name.lower() in k.lower()]
        hint = f" Возможно, вы имели в виду: {close}" if close else ""
        raise KeyError(f"Метод '{name}' не найден.{hint} Используйте list_methods().")
    return _METHODS[name]


def show(name):
    print(get(name))


def list_methods():
    width = max(len(k) for k in _ORDER) + 2
    for key in _ORDER:
        ru = _RU_NAMES.get(key, "")
        print(f"{key:<{width}} - {ru}")


# короткие алиасы
sh = show
met = list_methods


# ============================================================
# НЕЛИНЕЙНЫЕ УРАВНЕНИЯ
# ============================================================

_register("bisection", '''
def bisection(f, a, b, eps=1e-6, max_iter=1000):
    """Метод половинного деления для f(x) = 0 на [a, b]."""
    if f(a) * f(b) > 0:
        raise ValueError("знаки f(a) и f(b) должны быть разными")
    for i in range(max_iter):
        c = (a + b) / 2
        if abs(f(c)) < eps or (b - a) / 2 < eps:
            return c, i
        if f(a) * f(c) < 0:
            b = c
        else:
            a = c
    return c, max_iter

# пример:
# f = lambda x: x**3 - 2*x - 5
# root, iters = bisection(f, 1, 3)
''', ru_name="метод половинного деления (бисекция)")

_register("fixed_point_iteration", '''
def fixed_point_iteration(phi, x0, eps=1e-6, max_iter=1000):
    """Метод простой итерации: x = phi(x). Требует |phi'(x)|<1 у корня."""
    x_old = x0
    for i in range(max_iter):
        x_new = phi(x_old)
        if abs(x_new - x_old) < eps:
            return x_new, i
        x_old = x_new
    return x_new, max_iter

# пример: x^2-x-2=0 -> x=phi(x)=sqrt(x+2)
# phi = lambda x: (x + 2) ** 0.5
# root, iters = fixed_point_iteration(phi, x0=1.5)
''', ru_name="метод функциональной (простой) итерации")

_register("newton", '''
def newton(f, f_prime, x0, eps=1e-6, max_iter=1000):
    """Метод Ньютона: x_{n+1} = x_n - f(x_n)/f'(x_n)."""
    x_old = x0
    for i in range(max_iter):
        x_new = x_old - f(x_old) / f_prime(x_old)
        if abs(x_new - x_old) < eps:
            return x_new, i
        x_old = x_new
    return x_new, max_iter

# пример:
# f = lambda x: x**3 - 2*x - 5
# f_prime = lambda x: 3*x**2 - 2
# root, iters = newton(f, f_prime, x0=2)
''', ru_name="метод Ньютона (касательных)")

_register("newton_modified", '''
def newton_modified(f, f_prime_fixed, x0, eps=1e-6, max_iter=1000):
    """Модифицированный Ньютон — производная вычисляется ОДИН РАЗ в x0."""
    df0 = f_prime_fixed(x0)
    x_old = x0
    for i in range(max_iter):
        x_new = x_old - f(x_old) / df0
        if abs(x_new - x_old) < eps:
            return x_new, i
        x_old = x_new
    return x_new, max_iter

# пример:
# f = lambda x: np.exp(x) - x - 2
# f_prime = lambda x: np.exp(x) - 1
# root, iters = newton_modified(f, f_prime, x0=1)
''', ru_name="модифицированный метод Ньютона")

_register("chord_method", '''
def chord_method(f, a, b, eps=1e-6, max_iter=1000):
    """Метод хорд: прямая через (a,f(a)),(b,f(b)), пересечение с осью x."""
    if f(a) * f(b) > 0:
        raise ValueError("знаки f(a) и f(b) должны быть разными")
    for i in range(max_iter):
        c = a - f(a) * (b - a) / (f(b) - f(a))
        if abs(f(c)) < eps or abs(b - a) < eps:
            return c, i
        if f(a) * f(c) < 0:
            b = c
        else:
            a = c
    return c, max_iter

# пример:
# f = lambda x: x**3 - 2*x - 5
# root, iters = chord_method(f, 1, 3)
''', ru_name="метод хорд (секущих)")

_register("dichotomy_min", '''
def dichotomy_min(f, a, b, eps=1e-6, delta=1e-4, max_iter=1000):
    """Метод дихотомии для поиска МИНИМУМА унимодальной функции."""
    for i in range(max_iter):
        c = (a + b) / 2
        if abs(b - a) / 2 < eps:
            return c, i
        if f(c - delta / 2) < f(c + delta / 2):
            b = c
        else:
            a = c
    return c, max_iter

# пример:
# f = lambda x: (x - 3)**2 + 1
# x_min, iters = dichotomy_min(f, 0, 10)
''', ru_name="метод дихотомии (поиск минимума)")


# ============================================================
# СИСТЕМЫ НЕЛИНЕЙНЫХ УРАВНЕНИЙ
# ============================================================

_register("gauss_seidel_2d", '''
def gauss_seidel_2d(phi1, phi2, x0, y0, eps=1e-6, max_iter=1000):
    """Метод Гаусса-Зейделя для системы из 2 уравнений x=phi1, y=phi2."""
    x_old, y_old = x0, y0
    for i in range(max_iter):
        x_new = phi1(x_old, y_old)
        y_new = phi2(x_new, y_old)   # используем НОВОЕ x!
        if max(abs(x_new - x_old), abs(y_new - y_old)) < eps:
            return x_new, y_new, i
        x_old, y_old = x_new, y_new
    return x_new, y_new, max_iter

# пример: x=(y+5)/4, y=(x+8)/5
# phi1 = lambda x, y: (y + 5) / 4
# phi2 = lambda x, y: (x + 8) / 5
# x, y, iters = gauss_seidel_2d(phi1, phi2, 0, 0)
''', ru_name="итерация/Гаусс-Зейдель для систем (2 уравнения)")

_register("gauss_seidel_nd", '''
import numpy as np

def gauss_seidel_nd(phi, x0, eps=1e-6, max_iter=1000):
    """Метод Гаусса-Зейделя для системы из n уравнений (список функций phi)."""
    x_old = np.array(x0, dtype=float)
    n = len(x_old)
    for i in range(max_iter):
        x_new = x_old.copy()
        for j in range(n):
            x_new[j] = phi[j](x_new)
        if np.linalg.norm(x_new - x_old) < eps:
            return x_new, i
        x_old = x_new
    return x_new, max_iter

# пример:
# phi1 = lambda v: (v[1] + 5) / 4
# phi2 = lambda v: (v[0] + 8) / 5
# root, iters = gauss_seidel_nd([phi1, phi2], [0, 0])
''', ru_name="метод Гаусса-Зейделя для систем (n уравнений)")

_register("newton_2d", '''
def newton_2d(F1, F2, dF1dx, dF1dy, dF2dx, dF2dy, x0, y0, eps=1e-6, max_iter=1000):
    """Метод Ньютона для системы 2 уравнений, через формулу Крамера (без numpy.linalg)."""
    x_old, y_old = x0, y0
    for i in range(max_iter):
        F1_val = F1(x_old, y_old)
        F2_val = F2(x_old, y_old)
        a = dF1dx(x_old, y_old)
        b = dF1dy(x_old, y_old)
        c = dF2dx(x_old, y_old)
        d = dF2dy(x_old, y_old)
        det = a*d - b*c
        dx = (-F1_val*d + b*F2_val) / det
        dy = (-F2_val*a + c*F1_val) / det
        x_new = x_old + dx
        y_new = y_old + dy
        if abs(x_new - x_old) < eps and abs(y_new - y_old) < eps:
            return x_new, y_new, i
        x_old, y_old = x_new, y_new
    return x_new, y_new, max_iter

# пример: x^2+y^2=4, xy=2  (начальная точка НЕ x0=y0 - матрица вырождается!)
# F1 = lambda x, y: x**2 + y**2 - 4
# F2 = lambda x, y: x*y - 2
# dF1dx = lambda x, y: 2*x;  dF1dy = lambda x, y: 2*y
# dF2dx = lambda x, y: y;    dF2dy = lambda x, y: x
# x_ans, y_ans, iters = newton_2d(F1, F2, dF1dx, dF1dy, dF2dx, dF2dy, 1.5, 1.49)
''', ru_name="метод Ньютона в двумерном случае")

_register("newton_2d_modified", '''
def newton_2d_modified(F1, F2, x0, y0, eps=1e-6, max_iter=1000):
    """Модифицированный Ньютон 2D — производные a,b,c,d считаем ОДИН РАЗ в (x0,y0).
    ВНИМАНИЕ: формулы производных внутри зашиты под конкретную задачу x^2+y^2=4, xy=2 —
    замени a,b,c,d под свою систему!"""
    a = 2*x0
    b = 2*y0
    c = y0
    d = x0
    det = a*d - b*c
    x_old, y_old = x0, y0
    for i in range(max_iter):
        F1_val = F1(x_old, y_old)
        F2_val = F2(x_old, y_old)
        dx = (-F1_val*d + b*F2_val) / det
        dy = (-F2_val*a + c*F1_val) / det
        x_new = x_old + dx
        y_new = y_old + dy
        if abs(x_new - x_old) < eps and abs(y_new - y_old) < eps:
            return x_new, y_new, i
        x_old, y_old = x_new, y_new
    return x_new, y_new, max_iter

# пример:
# F1 = lambda x, y: x**2 + y**2 - 4
# F2 = lambda x, y: x*y - 2
# x_ans, y_ans, iters = newton_2d_modified(F1, F2, 1.5, 1.49)
''', ru_name="модифицированный метод Ньютона в двумерном случае")


# ============================================================
# ИНТЕРПОЛЯЦИЯ
# ============================================================

_register("linear_interpolation", '''
def linear_interpolation(x, x_values, y_values):
    """Линейная интерполяция: находит Y для x по массиву известных точек."""
    for i in range(len(x_values) - 1):
        x1 = x_values[i]
        x2 = x_values[i + 1]
        y1 = y_values[i]
        y2 = y_values[i + 1]
        if x1 <= x <= x2:
            return y1 + (y2 - y1) / (x2 - x1) * (x - x1)

# пример:
# x_values = [0, 2, 5, 8]
# y_values = [15, 18, 22, 20]
# y_new = [linear_interpolation(x, x_values, y_values) for x in [1,3,4,6,7]]
''', ru_name="линейная интерполяция")

_register("lagrange", '''
def lagrange(x, x_values, y_values):
    """Интерполяционный многочлен Лагранжа: считает Y в точке x."""
    n = len(x_values)
    result = 0
    for i in range(n):
        Li = 1
        for j in range(n):
            if j != i:
                Li *= (x - x_values[j]) / (x_values[i] - x_values[j])
        result += y_values[i] * Li
    return result

# пример:
# x_values = [0, 2, 5, 8]
# y_values = [15, 18, 22, 20]
# Y = lagrange(4, x_values, y_values)
''', ru_name="интерполяционный многочлен Лагранжа")

_register("cubic_spline", '''
def cubic_spline(x_values, y_values, x):
    """Кубическая сплайн-интерполяция (натуральный сплайн), без scipy."""
    n = len(x_values) - 1
    h = [x_values[i+1] - x_values[i] for i in range(n)]
    alpha = [0] * (n+1)
    for i in range(1, n):
        alpha[i] = 3*(y_values[i+1]-y_values[i])/h[i] - 3*(y_values[i]-y_values[i-1])/h[i-1]
    l = [1] + [0]*n
    mu = [0] * (n+1)
    z = [0] * (n+1)
    for i in range(1, n):
        l[i] = 2*(x_values[i+1]-x_values[i-1]) - h[i-1]*mu[i-1]
        mu[i] = h[i]/l[i]
        z[i] = (alpha[i] - h[i-1]*z[i-1])/l[i]
    l[n] = 1
    z[n] = 0
    c = [0] * (n+1)
    b = [0] * n
    d = [0] * n
    for j in range(n-1, -1, -1):
        c[j] = z[j] - mu[j]*c[j+1]
        b[j] = (y_values[j+1]-y_values[j])/h[j] - h[j]*(c[j+1]+2*c[j])/3
        d[j] = (c[j+1]-c[j])/(3*h[j])
    for i in range(n):
        if x_values[i] <= x <= x_values[i+1]:
            dx = x - x_values[i]
            return y_values[i] + b[i]*dx + c[i]*dx**2 + d[i]*dx**3

# пример:
# x_values = [0, 2, 5, 8]
# y_values = [15, 18, 22, 20]
# Y = cubic_spline(x_values, y_values, 4)
''', ru_name="кубическая сплайн-интерполяция")


# ============================================================
# МАТРИЦЫ
# ============================================================

_register("naive_matmul", '''
import numpy as np

def naive_matmul(A, B):
    """Наивное перемножение матриц через 3 вложенных цикла."""
    if A.shape[1] != B.shape[0]:
        raise ValueError("несовместимые размеры")
    n = A.shape[0]
    m = B.shape[1]
    p = A.shape[1]
    C = np.zeros([n, m])
    for i in range(n):
        for j in range(m):
            for k in range(p):
                C[i][j] += A[i][k] * B[k][j]
    return C

# пример:
# A = np.array([[1,2],[3,4]], dtype=float)
# B = np.array([[5,6],[7,8]], dtype=float)
# C = naive_matmul(A, B)
''', ru_name="наивный алгоритм перемножения матриц")

_register("strassen", '''
import numpy as np

def strassen(A, B):
    """Алгоритм Штрассена — только для размера = степень 2."""
    n = A.shape[0]
    if n == 1:
        return A * B
    mid = n // 2
    A11, A12 = A[:mid, :mid], A[:mid, mid:]
    A21, A22 = A[mid:, :mid], A[mid:, mid:]
    B11, B12 = B[:mid, :mid], B[:mid, mid:]
    B21, B22 = B[mid:, :mid], B[mid:, mid:]
    M1 = strassen(A11 + A22, B11 + B22)
    M2 = strassen(A21 + A22, B11)
    M3 = strassen(A11, B12 - B22)
    M4 = strassen(A22, B21 - B11)
    M5 = strassen(A11 + A12, B22)
    M6 = strassen(A21 - A11, B11 + B12)
    M7 = strassen(A12 - A22, B21 + B22)
    C11 = M1 + M4 - M5 + M7
    C12 = M3 + M5
    C21 = M2 + M4
    C22 = M1 - M2 + M3 + M6
    top = np.hstack((C11, C12))
    bottom = np.hstack((C21, C22))
    return np.vstack((top, bottom))

def strassen_padded(A, B):
    """Обёртка для матриц ЛЮБОГО размера: дополняет нулями до степени 2."""
    n = A.shape[0]
    size = 1
    while size < n:
        size *= 2
    A_pad = np.zeros((size, size))
    B_pad = np.zeros((size, size))
    A_pad[:n, :n] = A
    B_pad[:n, :n] = B
    C_pad = strassen(A_pad, B_pad)
    return C_pad[:n, :n]

# пример (любой размер, не только степень 2):
# A = np.random.randint(1, 10, (3, 3)).astype(float)
# B = np.random.randint(1, 10, (3, 3)).astype(float)
# C = strassen_padded(A, B)
''', ru_name="алгоритм Штрассена")


# ============================================================
# СОБСТВЕННЫЕ ЗНАЧЕНИЯ
# ============================================================

_register("eigenvalues_char_poly", '''
import numpy as np

def eigenvalues_via_char_poly(A):
    """Собственные значения через характеристический многочлен (np.poly + np.roots)."""
    coeffs = np.poly(A)
    eigenvalues = np.roots(coeffs)
    return eigenvalues

# пример:
# A = np.array([[2,-1,0],[-1,2,-1],[0,-1,2]])
# eigvals = eigenvalues_via_char_poly(A)
''', ru_name="собственные значения через характеристический многочлен")

_register("power_method", '''
import numpy as np

def naive_mult(a, b):
    """Умножение матрицы на вектор без @ (наивно, 2 цикла)."""
    n = a.shape[0]
    m = a.shape[1]
    c = np.zeros(n)
    for i in range(n):
        for j in range(m):
            c[i] += a[i, j] * b[j]
    return c

def power_method(a, n_iter=1000, tol=1e-9):
    """СТЕПЕННОЙ МЕТОД — находит НАИБОЛЬШЕЕ по модулю собственное значение матрицы.
    Идея: берём случайный вектор и многократно умножаем его на матрицу A.
    Вектор постепенно "разворачивается" вдоль направления, соответствующего
    самому большому по модулю собственному значению. Длина вектора на каждом
    шаге и есть приближение к этому собственному значению.
    Возвращает ОДНО число (только наибольшее собственное значение, не все!)."""
    n = a.shape[0]
    x_ = np.random.rand(n)
    length_x = 1
    for i in range(n_iter):
        x_ = naive_mult(a, x_)
        if abs(length_x - np.sqrt(np.sum(x_**2))) < tol:
            return np.sqrt(np.sum(x_**2))
        length_x = np.sqrt(np.sum(x_**2))
        x_ /= length_x

# пример: матрица A 3x3, нужно найти её наибольшее собственное значение
# A = np.array([[2.,-1.,0.],[-1.,2.,-1.],[0.,-1.,2.]])
# lam = power_method(A)
# print(lam)   -> выведет одно число, например 3.41421356
# (для проверки: np.linalg.eigvals(A) должно содержать это число среди прочих)
''', ru_name="степенной метод")

_register("power_method_shift", '''
import numpy as np

def naive_mult(a, b):
    n = a.shape[0]
    m = a.shape[1]
    c = np.zeros(n)
    for i in range(n):
        for j in range(m):
            c[i] += a[i, j] * b[j]
    return c

def power_method_shift(a, p_shift, n_iter=1000, tol=1e-9):
    """СТЕПЕННОЙ МЕТОД СО СДВИГОМ — находит собственное значение, которое
    становится наибольшим ПОСЛЕ сдвига матрицы на (A - p_shift*I).
    Зачем нужен сдвиг: обычный степенной метод находит только САМОЕ большое
    по модулю собственное значение. Если вычесть из матрицы p_shift*I, то
    собственные значения сдвигаются: lambda_new = lambda_old - p_shift, и то
    значение, которое было БЛИЖАЙШИМ к p_shift, после сдвига может стать
    наибольшим по модулю -- так можно "выловить" любое нужное собственное
    значение, подбирая p_shift близко к нему.
    В конце прибавляем p_shift обратно, чтобы вернуться к исходному значению."""
    n = a.shape[0]
    x_ = np.random.rand(n)
    length_x = 1
    a_shift = a - p_shift * np.eye(n)
    for i in range(n_iter):
        x_ = naive_mult(a_shift, x_)
        if abs(length_x - np.sqrt(np.sum(x_**2))) < tol:
            return np.sqrt(np.sum(x_**2)) + p_shift
        length_x = np.sqrt(np.sum(x_**2))
        x_ /= length_x

# пример: та же матрица, собственные значения ~ {3.41, 2.0, 0.59}
# A = np.array([[2.,-1.,0.],[-1.,2.,-1.],[0.,-1.,2.]])
# lam = power_method_shift(A, p_shift=0)     -> найдёт наибольшее (~3.41), как обычный power_method
# lam2 = power_method_shift(A, p_shift=2)    -> сдвиг около 2 "выловит" собственное значение ~2.0
# (p_shift подбирается из условия задачи - например, "близко к нулю" или конкретное число из билета)
''', ru_name="степенной метод со сдвигом")

_register("jacobi_rotation", '''
import numpy as np

def jacobi_rotation(A, tol=1e-10, max_iter=1000):
    """МЕТОД ВРАЩЕНИЙ (ЯКОБИ) — находит ВСЕ собственные значения и
    собственные векторы матрицы (только для СИММЕТРИЧНЫХ матриц!).
    Идея: на каждом шаге находим самый большой внедиагональный элемент A[p,q],
    и "поворачиваем" матрицу специальным углом theta так, чтобы именно этот
    элемент стал равен нулю (умножаем A слева и справа на матрицу поворота G).
    Повторяем, пока все внедиагональные элементы не станут близкими к нулю --
    тогда на диагонали матрицы A окажутся искомые собственные значения,
    а столбцы накопленной матрицы V - это собственные векторы."""
    A = A.astype(float).copy()
    n = A.shape[0]
    V = np.eye(n)
    for _ in range(max_iter):
        mask = ~np.eye(n, dtype=bool)
        idx = np.argmax(np.abs(A * mask))
        p, q = divmod(idx, n)
        if abs(A[p, q]) < tol:
            break
        if A[p, q] == 0:
            theta = np.pi / 4
        else:
            tau = (A[p, p] - A[q, q]) / (2 * A[p, q])
            t = np.sign(tau) / (abs(tau) + np.sqrt(1 + tau**2))
            theta = np.arctan(t)
        c, s = np.cos(theta), np.sin(theta)
        G = np.eye(n)
        G[p, p] = c;  G[p, q] = -s
        G[q, p] = s;  G[q, q] = c
        A = G.T @ A @ G
        V = V @ G
    eigenvalues = np.diag(A)
    return eigenvalues, V

# пример: матрица ДОЛЖНА быть симметричной (A[i][j] == A[j][i])
# A = np.array([[4.,1.,1.],[1.,3.,1.],[1.,1.,2.]])
# eigvals, eigvecs = jacobi_rotation(A)
# print(eigvals)    -> массив из всех собственных значений (не одно, как в степенном методе!)
# print(eigvecs)    -> матрица, столбцы которой - собственные векторы
# проверка сходимости: A @ eigvecs[:,i] должно быть ~ eigvals[i] * eigvecs[:,i]
''', ru_name="метод вращений (Якоби)")

_register("qr_algorithm", '''
import numpy as np

def qr_decomposition_gs(A):
    """Вспомогательная функция: QR-разложение методом Грама-Шмидта."""
    A = np.array(A, dtype=float)
    m, n = A.shape
    Q = np.zeros((m, n))
    R = np.zeros((n, n))
    for j in range(n):
        u = A[:, j].copy()
        for i in range(j):
            R[i, j] = Q[:, i] @ A[:, j]
            u -= R[i, j] * Q[:, i]
        R[j, j] = np.sqrt(sum(u**2))
        Q[:, j] = u / R[j, j]
    return Q, R

def multiply_naive(a, b):
    n = a.shape[0]; m = a.shape[1]; p = b.shape[1]
    c = np.zeros((n, p))
    for i in range(n):
        for j in range(p):
            for k in range(m):
                c[i, j] += a[i, k] * b[k, j]
    return c

def qr_algorithm(A, epsilon):
    """QR-АЛГОРИТМ — находит ВСЕ собственные значения матрицы (не одно, как
    степенной метод!). Идея: раскладываем A = Q@R (QR-разложение), затем
    СОБИРАЕМ матрицу обратно в другом порядке: A_new = R@Q (поменяли местами!).
    У A_new ТЕ ЖЕ собственные значения, что у A, но она "более диагональная".
    Повторяем этот процесс много раз -- матрица постепенно становится почти
    треугольной, и числа на диагонали сходятся к собственным значениям.
    Останавливаемся, когда все элементы НИЖЕ диагонали стали близки к нулю."""
    Q, R = qr_decomposition_gs(A)
    A_k = np.array(multiply_naive(R, Q))
    if np.max(np.abs(np.tril(A_k, -1))) < epsilon:
        return np.diag(A_k)
    return qr_algorithm(A_k, epsilon)

# пример: находим ВСЕ собственные значения матрицы 3x3 за один вызов
# A = np.array([[2.,-1.,0.],[-1.,2.,-1.],[0.,-1.,2.]])
# eigvals = qr_algorithm(A, epsilon=1e-8)
# print(eigvals)   -> массив из всех собственных значений, например [3.41, 2.0, 0.59]
# (epsilon - точность: чем меньше, тем больше итераций потребуется)
''', ru_name="QR-алгоритм")

_register("schur_decomposition", '''
import numpy as np

def qr_decomposition_gs(A):
    """Вспомогательная функция: QR-разложение методом Грама-Шмидта."""
    A = np.array(A, dtype=float)
    m, n = A.shape
    Q = np.zeros((m, n))
    R = np.zeros((n, n))
    for j in range(n):
        u = A[:, j].copy()
        for i in range(j):
            R[i, j] = Q[:, i] @ A[:, j]
            u -= R[i, j] * Q[:, i]
        R[j, j] = np.sqrt(sum(u**2))
        Q[:, j] = u / R[j, j]
    return Q, R

def multiply_naive(a, b):
    n = a.shape[0]; m = a.shape[1]; p = b.shape[1]
    c = np.zeros((n, p))
    for i in range(n):
        for j in range(p):
            for k in range(m):
                c[i, j] += a[i, k] * b[k, j]
    return c

def schur_decomposition(T, U, iterations):
    """РАЗЛОЖЕНИЕ ШУРА — представляет матрицу A в виде A = U @ T @ U^T, где
    U - ортогональная матрица (U^T @ U = единичная), а T - верхнетреугольная
    (или почти треугольная, "блочно-треугольная") матрица. На диагонали T
    стоят собственные значения A (теорема Шура: для ЛЮБОЙ квадратной матрицы
    такое разложение существует, в отличие от диагонализации, которая
    существует не всегда).
    По сути это ТОТ ЖЕ процесс, что в QR-алгоритме (повторяем QR-разложение),
    только дополнительно накапливаем матрицу U = U_0 @ Q_1 @ Q_2 @ ... ,
    которая в итоге и даёт ортогональный множитель.
    Вызывать с T = A (исходная матрица), U = np.eye(n) (единичная матрица)."""
    if iterations == 0:
        return U, T
    Q, R = qr_decomposition_gs(T)
    T_new = multiply_naive(R, Q)
    U_new = multiply_naive(U, Q)
    return schur_decomposition(T_new, U_new, iterations - 1)

# пример: матрица 4x4, нужно найти разложение A = U @ T @ U^T
# A = np.array([[5.,1.,2.,3.],[1.,6.,4.,9.],[2.,4.,7.,10.],[3.,9.,10.,8.]])
# n = A.shape[0]
# U, T = schur_decomposition(A, np.eye(n), iterations=100)  # iterations - кол-во повторов QR
# print(T)    -> почти треугольная матрица, на диагонали - собственные значения
# проверка: U @ T @ U.T должно совпасть с исходной A (с учётом погрешности округления)
# проверка нормальности матрицы: A @ A.T == A.T @ A ? (если да - матрица "нормальная",
# и тогда T получится ТОЧНО диагональной, а не просто треугольной)
''', ru_name="разложение Шура")

_register("qr_decomposition", '''
import numpy as np

def qr_decomposition_gs(A):
    """QR-РАЗЛОЖЕНИЕ (метод Грама-Шмидта) — представляет матрицу A в виде
    A = Q @ R, где Q - ортогональная матрица (её столбцы - единичные и
    взаимно перпендикулярные векторы, Q^T @ Q = единичная матрица), а R -
    верхнетреугольная матрица (все элементы НИЖЕ диагонали равны нулю).
    Идея метода Грама-Шмидта: берём столбцы матрицы A по очереди и делаем
    их взаимно перпендикулярными (ортогонализация) и единичной длины
    (нормировка) - получаем столбцы Q. Коэффициенты, "потраченные" на эту
    ортогонализацию, и есть элементы матрицы R.
    QR-разложение - базовый "строительный блок" для QR-алгоритма и
    разложения Шура (оба многократно вызывают именно эту функцию)."""
    A = np.array(A, dtype=float)
    m, n = A.shape
    Q = np.zeros((m, n))
    R = np.zeros((n, n))
    for j in range(n):
        u = A[:, j].copy()
        for i in range(j):
            R[i, j] = Q[:, i] @ A[:, j]
            u -= R[i, j] * Q[:, i]
        R[j, j] = np.sqrt(sum(u**2))
        Q[:, j] = u / R[j, j]
    return Q, R

# пример: разложить матрицу 3x3 на Q (ортогональную) и R (треугольную)
# A = np.array([[4.,1.,2.],[1.,3.,1.],[2.,1.,5.]])
# Q, R = qr_decomposition_gs(A)
# print(Q)   -> ортогональная матрица
# print(R)   -> верхнетреугольная матрица (под диагональю - нули)
# проверка 1: Q @ R должно ТОЧНО совпасть с исходной A
# проверка 2: Q.T @ Q должно быть единичной матрицей (np.eye(n))
''', ru_name="QR-разложение")


# ============================================================
# ОДУ
# ============================================================

_register("euler_method", '''
import numpy as np

def f(x, y):
    return -y   # ЗАМЕНИ под своё уравнение dy/dx = f(x,y)

def euler_method(x0, y0, h, a, b):
    """МЕТОД ЭЙЛЕРА — самый простой способ численно решить ОДУ dy/dx=f(x,y).
    Идея: знаем точку (x,y) и наклон кривой в ней (это f(x,y)). Считаем, что
    на маленьком шаге h кривая ведёт себя как ПРЯМАЯ с этим наклоном:
    y_новое = y_старое + h * f(x_старое, y_старое).
    Повторяем шаг за шагом от начальной точки x0 до конца отрезка b.
    Это метод 1-го порядка точности (самый грубый, но самый простой)."""
    x_points = np.arange(a, b, h)
    y_points = [y0]
    for x in x_points:
        y_points.append(y_points[-1] + h * f(x, y_points[-1]))
    return x_points, y_points[:-1]

# пример: решить dy/dx = -y, начальное условие y(0)=-1, на отрезке [0,5] с шагом 0.1
# (не забудь поменять функцию f(x,y) выше под своё уравнение из условия задачи!)
# x, y = euler_method(x0=0, y0=-1, h=0.1, a=0, b=5)
# постройка графика: plt.plot(x, y)
''', ru_name="метод Эйлера")

_register("euler_predictor_corrector", '''
def f(t, y):
    return -y   # ЗАМЕНИ под своё уравнение

def euler_predictor_corrector(y, t, h, t_end):
    """МЕТОД ПРЕДИКТОРА-КОРРЕКТОРА ЭЙЛЕРА — улучшенная версия обычного Эйлера.
    Проблема обычного Эйлера: наклон f(x,y) берём только в НАЧАЛЕ шага, а на
    самом деле кривая за шаг успевает изогнуться, и наклон в конце уже другой.
    Решение - метод в 2 действия:
    1) ПРЕДИКТОР: сначала грубо прикидываем y в конце шага обычным Эйлером
       (y_delta) - это просто "черновая" оценка, куда мы примерно придём.
    2) КОРРЕКТОР: усредняем наклон в НАЧАЛЕ шага f(t,y) и наклон в КОНЦЕ шага
       f(t_new, y_delta) - и используем это среднее для настоящего шага.
    Это даёт точность 2-го порядка (точнее простого Эйлера).
    ВНИМАНИЕ: t_end здесь - это конечная точка по ВРЕМЕНИ (когда t превысит
    t_end, рекурсия остановится), а НЕ точность/допуск ошибки!"""
    y_delta = y + h * f(t, y)               # предиктор (черновая оценка)
    t_new = t + h
    y_new = y + (h / 2) * (f(t, y) + f(t_new, y_delta))   # корректор (уточнение)
    if t > t_end:
        return y_new, t_new
    return euler_predictor_corrector(y_new, t_new, h, t_end)

# пример: dy/dt=-y, начальное условие y=-1 при t=0, шаг h=0.1, считаем до t_end=5
# (не забудь поменять функцию f(t,y) выше под своё уравнение из условия задачи!)
# y_final, t_final = euler_predictor_corrector(y=-1, t=0, h=0.1, t_end=5)
''', ru_name="метод предиктора-корректора Эйлера")

_register("runge_kutta_4", '''
def f(t, y):
    return -y   # ЗАМЕНИ под своё уравнение

def runge_kutta_4(y, t, h, t_end):
    """МЕТОД РУНГЕ-КУТТЫ 4-ГО ПОРЯДКА — самый точный из "школьных" методов
    решения ОДУ. Идея: вместо того, чтобы брать наклон f(x,y) в одной точке
    (как в Эйлере) или в двух точках (как в предикторе-корректоре), берём
    наклон в ЧЕТЫРЁХ пробных точках внутри шага:
      k1 - наклон в начале шага
      k2 - наклон в середине шага (используя прогноз по k1)
      k3 - наклон СНОВА в середине, но используя уточнение по k2 (точнее)
      k4 - наклон в конце шага (используя прогноз по k3)
    Затем берём ВЗВЕШЕННОЕ среднее этих 4 наклонов (с весами 1,2,2,1) -
    это даёт точность 4-го порядка, гораздо точнее простого Эйлера.
    ВНИМАНИЕ: t_end - конечная точка по ВРЕМЕНИ, а не допуск ошибки!"""
    k1 = h * f(t, y)
    k2 = h * f(t + h / 2, y + k1 / 2)
    k3 = h * f(t + h / 2, y + k2 / 2)
    k4 = h * f(t + h, y + k3)
    y_new = y + (k1 + 2 * k2 + 2 * k3 + k4) / 6
    t_new = t + h
    if t > t_end:
        return y_new, t_new
    return runge_kutta_4(y_new, t_new, h, t_end)

# пример: dy/dt=-y, начальное условие y=-1 при t=0, шаг h=0.1, считаем до t_end=5
# (не забудь поменять функцию f(t,y) выше под своё уравнение из условия задачи!)
# y_final, t_final = runge_kutta_4(y=-1, t=0, h=0.1, t_end=5)
''', ru_name="метод Рунге-Кутты 4-го порядка")

_register("adams_bashforth4", '''
def f(t, y):
    return -y   # ЗАМЕНИ под своё уравнение

def adams_bashforth4(y, y1, y2, y3, t, h, epsilon):
    """МЕТОД АДАМСА-БАШФОРТА 4-го порядка — МНОГОШАГОВЫЙ метод (в отличие от
    Эйлера/РК4, которые одношаговые - им хватало только ТЕКУЩЕЙ точки).
    Идея: вместо того, чтобы на каждом шаге заново считать пробные точки
    (как k1..k4 в Рунге-Кутте), используем уже ВЫЧИСЛЕННЫЕ наклоны f() в
    4 ПРЕДЫДУЩИХ точках (t, t-h, t-2h, t-3h) с фиксированными весами
    (55,-59,37,-9)/24 - это экономит вычисления (не нужно искать новые
    пробные точки), но требует, чтобы у нас уже было 4 стартовые значения
    y, y1, y2, y3 (их обычно получают методом Рунге-Кутты на первых шагах,
    т.к. Адамс сам по себе не может стартовать с одной точки).
    y - значение в точке t (самое новое из известных)
    y1, y2, y3 - значения в точках t-h, t-2h, t-3h (более старые)
    epsilon - порог изменения функции, при котором останавливаем рекурсию
    (метод ЯВНЫЙ - новое значение не входит в правую часть формулы)."""
    t1, t2, t3 = t - h, t - 2*h, t - 3*h
    y_new = y + h/24 * (55*f(t, y) - 59*f(t1, y1) + 37*f(t2, y2) - 9*f(t3, y3))
    t_new = t + h
    if abs(h * f(t_new, y_new)) < epsilon:
        return y_new, t_new
    return adams_bashforth4(y_new, y, y1, y2, t_new, h, epsilon)

# пример: нужно 4 стартовые точки - получим их методом РК4 на первых 3 шагах
# (не забудь поменять функцию f(t,y) выше под своё уравнение из условия задачи!)
# h = 0.1
# y0, t0 = -1, 0                                   # начальное условие
# y1_, t1_ = runge_kutta_4(y0, t0, h, t0+h*0.5)     # разгон: 1 шаг РК4
# y2_, t2_ = runge_kutta_4(y1_, t1_, h, t1_+h*0.5)  # разгон: ещё 1 шаг
# y3_, t3_ = runge_kutta_4(y2_, t2_, h, t2_+h*0.5)  # разгон: ещё 1 шаг
# y_final, t_final = adams_bashforth4(y3_, y2_, y1_, y0, t3_, h, epsilon=1e-6)
''', ru_name="метод Адамса-Башфорта")

_register("adams_moulton4", '''
def f(t, y):
    return -y   # ЗАМЕНИ под своё уравнение

def adams_moulton4_pc(y, y1, y2, y3, t, h, epsilon):
    """МЕТОД АДАМСА-МУЛТОНА 4-го порядка — НЕЯВНАЯ версия метода Адамса
    (Адамс-Башфорт выше - явный). Разница: в формуле для y_new участвует
    f(t_new, y_new) - то есть значение в ТОЙ ЖЕ точке, которую мы ищем!
    Это нельзя решить напрямую (неизвестное в обеих частях формулы), поэтому
    используем схему ПРЕДИКТОР-КОРРЕКТОР:
    1) ПРЕДИКТОР: считаем y_pred обычным Адамсом-Башфортом (явная формула)
    2) КОРРЕКТОР: подставляем y_pred вместо неизвестного y_new в неявную
       формулу Адамса-Мултона - получаем уточнённое значение y_new
    Неявные методы обычно ТОЧНЕЕ и УСТОЙЧИВЕЕ явных (особенно для "жёстких"
    систем ОДУ), но дороже по вычислениям из-за двух шагов вместо одного."""
    t1, t2, t3 = t - h, t - 2*h, t - 3*h
    t_new = t + h
    y_pred = y + h/24 * (55*f(t, y) - 59*f(t1, y1) + 37*f(t2, y2) - 9*f(t3, y3))  # предиктор (Башфорт)
    y_new = y + h/24 * (9*f(t_new, y_pred) + 19*f(t, y) - 5*f(t1, y1) + f(t2, y2))  # корректор (Мултон)
    if abs(h * f(t_new, y_new)) < epsilon:
        return y_new, t_new
    return adams_moulton4_pc(y_new, y, y1, y2, t_new, h, epsilon)

# пример: нужны те же 4 стартовые точки, что и для Адамса-Башфорта (см. выше)
# (не забудь поменять функцию f(t,y) выше под своё уравнение из условия задачи!)
# y_final, t_final = adams_moulton4_pc(y3_, y2_, y1_, y0, t3_, h=0.1, epsilon=1e-6)
''', ru_name="метод Адамса-Мултона")


# ============================================================
# ФУРЬЕ
# ============================================================

_register("dft_idft", '''
import math

def dft(x):
    """ДИСКРЕТНОЕ ПРЕОБРАЗОВАНИЕ ФУРЬЕ (ДПФ) — переводит сигнал из временной
    области (просто числа x[0], x[1], ..., измеренные в разные моменты) в
    ЧАСТОТНУЮ область (X[0], X[1], ... - сколько "присутствует" каждой частоты
    в исходном сигнале). Каждое X[n] получается так: берём ВСЕ значения
    сигнала x[k], умножаем каждое на "вращающийся" комплексный множитель
    cos(angle) - i*sin(angle) (формула Эйлера для e^(-i*angle)) и складываем.
    Угол зависит от произведения n*k - это и "ищет" совпадение сигнала
    с волной частоты n. Сложность O(n^2) - это и есть недостаток ДПФ
    (для больших сигналов медленно), который устраняет БПФ (см. ниже)."""
    X = [0] * len(x)
    for n in range(len(x)):
        for k in range(len(x)):
            angle = 2 * math.pi * n * k / len(x)
            X[n] += x[k] * (math.cos(angle) - 1j * math.sin(angle))
    return X

def idft(X):
    """ОБРАТНОЕ ДПФ — восстанавливает исходный сигнал из частотного спектра.
    Формула почти такая же, как у прямого ДПФ, только знак угла меняется
    на противоположный (+ вместо -, то есть e^(+i*angle)), и в конце делим
    на длину сигнала (нормировка)."""
    x = [0] * len(X)
    for k in range(len(X)):
        for n in range(len(X)):
            angle = 2 * math.pi * n * k / len(X)
            x[k] += X[n] * (math.cos(angle) + 1j * math.sin(angle))
        x[k] /= len(X)
    return x

# пример: берём сигнал длины 8, считаем его спектр, потом восстанавливаем обратно
# x = [1, 2, 3, 4, 5, 6, 7, 8]
# X = dft(x)
# x_restored = idft(X)   # должно совпасть с исходным x (с учётом погрешности округления)
#
# амплитудный спектр (что чаще всего просят построить графиком):
# amplitudes = [abs(v) for v in X]
# plt.stem(amplitudes)   # пики показывают, какие частоты присутствуют в сигнале
''', ru_name="дискретное и обратное преобразование Фурье (ДПФ)")

_register("fft", '''
import cmath

def fft(x):
    """БЫСТРОЕ ПРЕОБРАЗОВАНИЕ ФУРЬЕ (БПФ, алгоритм Кули-Тьюки) — даёт ТОТ ЖЕ
    результат, что и обычное ДПФ, но за O(n*log(n)) вместо O(n^2) - это
    огромное ускорение для больших сигналов.
    Идея ("разделяй и властвуй"): ДПФ сигнала длины n можно разбить на ДПФ
    двух сигналов длины n/2 (чётные и нечётные элементы исходного сигнала),
    а затем "склеить" результаты с помощью поворотных коэффициентов
    (e^(-2*pi*i*k/n)) - это и есть строки T и финальный return.
    Рекурсия продолжается, пока сигнал не уменьшится до длины 1 (там ДПФ
    одного числа - это само число).
    ТРЕБОВАНИЕ: длина сигнала ДОЛЖНА быть степенью 2 (как и в Штрассене -
    если длина другая, нужно дополнить сигнал нулями до степени 2)."""
    n = len(x)
    if n == 1:
        return x
    if n % 2 != 0:
        raise ValueError("длина сигнала должна быть степенью 2 (дополни нулями)")

    even = fft(x[0::2])   # ДПФ чётных элементов (рекурсивно)
    odd = fft(x[1::2])    # ДПФ нечётных элементов (рекурсивно)

    T = [cmath.exp(-2j * cmath.pi * k / n) * odd[k] for k in range(n // 2)]

    return [even[k] + T[k] for k in range(n // 2)] + \\
           [even[k] - T[k] for k in range(n // 2)]

# пример: сигнал длины 8 (степень 2 - подходит без дополнения)
# x = [1, 2, 3, 4, 5, 6, 7, 8]
# X = fft(x)
# print(X)   -> тот же результат, что dft(x), но считается быстрее для больших n
#
# если длина сигнала не степень 2 (например 6), дополни нулями до 8:
# x_padded = x + [0] * (8 - len(x))
# X = fft(x_padded)
''', ru_name="быстрое преобразование Фурье (БПФ)")

