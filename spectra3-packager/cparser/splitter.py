import ast
import copy


class _ReplaceVarWithFalse(ast.NodeTransformer):
    def __init__(self, varname):
        self.varname = varname

    def visit_Name(self, node):
        if node.id == self.varname:
            return ast.copy_location(ast.Constant(False), node)
        return node


class _FoldBool(ast.NodeTransformer):
    def _fold(self, node):
        for n in ast.walk(node):
            if isinstance(
                n,
                (
                    ast.Name,
                    ast.Call,
                    ast.Attribute,
                    ast.Subscript,
                    ast.Lambda,
                    ast.NamedExpr,
                ),
            ):
                return None
        try:
            return eval(
                compile(ast.Expression(node), "<fold>", "eval"), {"__builtins__": {}}
            )
        except Exception:
            return None

    def visit_Compare(self, node):
        node = self.generic_visit(node)
        result = self._fold(node)
        if result is not None:
            return ast.copy_location(ast.Constant(result), node)
        return node

    def visit_BoolOp(self, node):
        node = self.generic_visit(node)
        values = []
        for value in node.values:
            result = self._fold(value)
            if result is None:
                values.append(value)
                continue
            if isinstance(node.op, ast.And) and not result:
                return ast.copy_location(ast.Constant(False), node)
            if isinstance(node.op, ast.Or) and result:
                return ast.copy_location(ast.Constant(True), node)
        node.values = values
        if not node.values:
            return ast.copy_location(ast.Constant(isinstance(node.op, ast.And)), node)
        if len(node.values) == 1:
            return node.values[0]
        return node


class BranchNullifier(ast.NodeTransformer):
    def __init__(self, varname):
        self.varname = varname

    def _simplify_test(self, test):
        test = copy.deepcopy(test)
        test = _ReplaceVarWithFalse(self.varname).visit(test)
        test = _FoldBool().visit(test)
        return ast.fix_missing_locations(test)

    @staticmethod
    def _as_bool_const(test):
        if isinstance(test, ast.Constant) and isinstance(test.value, bool):
            return test.value
        return None

    def _strip_chain(self, node):
        node.body = [self.visit(n) for n in node.body]
        node.body = [n for n in node.body if n is not None]

        if len(node.orelse) == 1 and isinstance(node.orelse[0], ast.If):
            replacement = self._strip_chain(node.orelse[0])
            node.orelse = (
                replacement
                if isinstance(replacement, list)
                else ([replacement] if replacement is not None else [])
            )
        else:
            node.orelse = [self.visit(n) for n in node.orelse]
            node.orelse = [n for n in node.orelse if n is not None]

        node.test = self._simplify_test(node.test)
        const = self._as_bool_const(node.test)

        if const is True:
            return node.body if node.body else None
        if const is False:
            return node.orelse if node.orelse else None

        return node

    def visit_If(self, node):
        return self._strip_chain(node)

    def visit_IfExp(self, node):
        node.body = self.visit(node.body)
        node.orelse = self.visit(node.orelse)
        node.test = self._simplify_test(node.test)
        const = self._as_bool_const(node.test)

        if const is True:
            return node.body
        if const is False:
            return node.orelse

        return node


def nullify_branches(pycode, varname):
    tree = ast.parse(pycode)
    tree = BranchNullifier(varname).visit(tree)
    tree = ast.fix_missing_locations(tree)
    return ast.unparse(tree)
