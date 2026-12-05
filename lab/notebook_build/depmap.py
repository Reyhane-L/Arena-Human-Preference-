import json, ast, builtins, sys
nb = json.load(open('arena-preference-project_FINAL_v2.ipynb')); C = nb['cells']
def names(src):
    try: t = ast.parse(src)
    except SyntaxError: return set(), set()
    defs, uses = set(), set()
    for n in ast.walk(t):
        if isinstance(n, ast.Name):
            (defs if isinstance(n.ctx, ast.Store) else uses).add(n.id)
        elif isinstance(n, (ast.FunctionDef, ast.ClassDef)): defs.add(n.name)
        elif isinstance(n, ast.Import) or isinstance(n, ast.ImportFrom):
            for a in n.names: defs.add((a.asname or a.name).split('.')[0])
        elif isinstance(n, ast.arg): defs.add(n.arg)
    return defs, uses
info = {i: names(''.join(c['source'])) for i, c in enumerate(C) if c['cell_type'] == 'code'}
B = set(dir(builtins)) | {'display', 'get_ipython'}
targets = [int(x) for x in sys.argv[1].split(',')]
need_cells = set(); frontier = list(targets)
while frontier:
    i = frontier.pop()
    d, u = info[i]
    for name in u - d - B:
        src = [j for j in info if j < i and name in info[j][0]]
        if src:
            j = max(src)
            if j not in need_cells and j not in targets: need_cells.add(j); frontier.append(j)
        else:
            print(f'  cell {i}: no definer for {name}')
print(sorted(need_cells))
# which names each needed cell supplies
supply = {}
frontier = list(targets); seen=set()
while frontier:
    i = frontier.pop(); d,u = info[i]
    for name in u - d - B:
        src = [j for j in info if j < i and name in info[j][0]]
        if src:
            j = max(src); supply.setdefault(j, set()).add(name)
            if j not in seen and j not in targets: seen.add(j); frontier.append(j)
for j in sorted(supply): print(j, sorted(supply[j])[:40])
