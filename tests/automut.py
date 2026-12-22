"""Automatic mutation testing (no hand-picked bugs): every comparison, and/or, not, boolean and numeric constant in the package
is mutated once (no hand-picking). Survivors = behaviour no test pins down (or an equivalent mutant)."""
import ast, json, os, pathlib, random, shutil, subprocess, sys, tempfile, time

ROOT = pathlib.Path(__file__).resolve().parent.parent
FILES = ["parser.py", "trace.py", "validator.py", "facts.py", "rules.py", "signatures.py", "protocol.py", "knowledgebase.py", "metrics.py", "features.py", "bayes.py", "diagnosis.py"]
SWAP_CMP = {ast.Eq: ast.NotEq, ast.NotEq: ast.Eq, ast.Lt: ast.LtE, ast.LtE: ast.Lt, ast.Gt: ast.GtE, ast.GtE: ast.Gt,
            ast.In: ast.NotIn, ast.NotIn: ast.In, ast.Is: ast.IsNot, ast.IsNot: ast.Is}


if os.environ.get("AUTOMUT_FILES"):                     # e.g. AUTOMUT_FILES=bayes.py,features.py
    FILES = os.environ["AUTOMUT_FILES"].split(",")
# AUTOMUT_TESTS=tests.test_evaluate restricts which tests run per mutant (faster; use only when the file has its own test module)


class Mutator(ast.NodeTransformer):
    def __init__(self, target):
        self.target, self.i, self.desc = target, 0, None

    def _hit(self, node, what):
        hit = self.i == self.target
        self.i += 1
        if hit:
            self.desc = f"line {node.lineno}: {what}"
        return hit

    def visit_Compare(self, node):
        self.generic_visit(node)
        for k, op in enumerate(node.ops):
            if type(op) in SWAP_CMP and self._hit(node, f"{type(op).__name__}->{SWAP_CMP[type(op)].__name__}"):
                node.ops[k] = SWAP_CMP[type(op)]()
        return node

    def visit_BoolOp(self, node):
        self.generic_visit(node)
        if self._hit(node, "and<->or"):
            node.op = ast.Or() if isinstance(node.op, ast.And) else ast.And()
        return node

    def visit_UnaryOp(self, node):
        self.generic_visit(node)
        if isinstance(node.op, ast.Not) and self._hit(node, "remove not"):
            return node.operand
        return node

    def visit_Constant(self, node):
        v = node.value
        if isinstance(v, bool):
            if self._hit(node, f"{v}->{not v}"):
                return ast.copy_location(ast.Constant(not v), node)
        elif isinstance(v, int):
            if self._hit(node, f"{v}->{v + 1}"):
                return ast.copy_location(ast.Constant(v + 1), node)
        elif isinstance(v, float):
            nv = round(v - 0.15 if v > 0.5 else v + 0.15, 2)
            if self._hit(node, f"{v}->{nv}"):
                return ast.copy_location(ast.Constant(nv), node)
        return node


def count_sites(src):
    m = Mutator(-1)
    m.visit(ast.parse(src))
    return m.i


def run_suite(cwd):
    try:
        r = subprocess.run([sys.executable, "-m", "unittest", *(os.environ["AUTOMUT_TESTS"].split(",") if os.environ.get("AUTOMUT_TESTS") else ["discover"]), "-f"], cwd=cwd, capture_output=True, text=True, timeout=120)
        return r.returncode
    except subprocess.TimeoutExpired:
        return 1   # a hang counts as detected


def main(start, end):
    work = pathlib.Path(tempfile.mkdtemp()) / "proj"
    shutil.copytree(ROOT, work, ignore=shutil.ignore_patterns("__pycache__", "*.zip", ".git"))
    jobs = []
    for f in FILES:
        src = (ROOT / "iso8583_agent" / f).read_text()
        jobs += [(f, i) for i in range(count_sites(src))]
    random.Random(1).shuffle(jobs)
    jobs = jobs[start:end]
    print(json.dumps({"total_sites": len(jobs)}), flush=True)
    for f, i in jobs:
        path = work / "iso8583_agent" / f
        original = path.read_text()
        m = Mutator(i)
        tree = m.visit(ast.parse(original))
        ast.fix_missing_locations(tree)
        path.write_text(ast.unparse(tree))
        t0 = time.time()
        try:
            killed = run_suite(work) != 0
        finally:
            path.write_text(original)
        print(json.dumps({"file": f, "site": i, "desc": m.desc, "killed": killed, "s": round(time.time() - t0, 1)}), flush=True)
    print(json.dumps({"done": True}), flush=True)


def summary(paths):
    rows = [json.loads(l) for p in paths for l in open(p) if '"file"' in l]
    killed = sum(r["killed"] for r in rows)
    print(f"mutants: {len(rows)}  killed: {killed}  survived: {len(rows) - killed}  score: {killed / max(1, len(rows)):.1%}")
    for r in sorted((r for r in rows if not r["killed"]), key=lambda r: (r["file"], int(r["desc"].split()[1].rstrip(":")))):
        print(f"  survivor  {r['file']:16s} {r['desc']}")


if __name__ == "__main__":
    if sys.argv[1] == "--summary":
        summary(sys.argv[2:])
    else:
        main(int(sys.argv[1]), int(sys.argv[2]))
