# JSON Interoperability

Many of the classes and objects in Brush can be serialized to and from json. 
This is achieved using the [cpp json](https://github.com/nlohmann/json) package. 
It means you can, for example, write programs as Python dictionaries like so:


```python

json_program = {
    "Tree": [
        { "node_type":"Add", "is_weighted": True },
        { "node_type":"Terminal", "feature":"x1"},
        { "node_type":"Terminal", "feature":"x2"}
    ],
    "is_fitted_":False
}

```

This program is a weighted addition of `x1` and `x2`, i.e., $$c_1 x_1 + c_2 x_2$$. 
Note the dictionary must contain keys for all members of the Program class, `Tree` and `is_fitted_`. 
We can turn this directly into a regressor: 

```python

PRG = Regressor(json_program)
print( "program:", PRG.get_model())

```

## Boolean conditions

`And` and `Or` combine two Boolean conditions for each sample. `All` and `Any`
combine two to 64 Boolean conditions for each sample: `All` is true when every
condition is true, while `Any` is true when at least one is true. These hard
conditions can be used as the first child of `SplitOn`. They do not combine
different patients and do not have gradients through the Boolean decision.
Boolean features reject NaN and infinity; handle missing values before using
them. Comparisons are also two-valued and do not propagate missing values:
for example, `Geq` returns false for a NaN operand, and `Not` reverses that result.

For example, the following program returns 1 if at least one of three Boolean
features is true, and 0 otherwise:

```python
json_program = {
    "Tree": [
        {"node_type": "SplitOn"},
        {"node_type": "Any", "arg_types": ["ArrayB", "ArrayB", "ArrayB"]},
        {"node_type": "Terminal", "feature": "a", "feature_type": "ArrayB"},
        {"node_type": "Terminal", "feature": "b", "feature_type": "ArrayB"},
        {"node_type": "Terminal", "feature": "c", "feature_type": "ArrayB"},
        {"node_type": "Constant", "feature": "constF", "W": 1, "weight_is_fixed": True},
        {"node_type": "Constant", "feature": "constF", "W": 0, "weight_is_fixed": True},
    ],
    "is_fitted_": False,
}
```

Set `arg_types` to one `ArrayB` entry per condition for three to 64 inputs;
without it, `Any` and `All` default to two inputs. Include their names in the
`functions` parameter to make them available to the search space. When
specifying a function set, include `SplitOn` as well to use these conditions
in numerical prediction trees.

During evolution, insertion and deletion can add or remove a child from an
unlocked `Any` or `All` group without increasing its depth. New groups start
with two to five children and can grow to 64.

For `Geq(x, c)` or `Geq(c, x)`, where `c` is an unfixed floating-point
constant, fitting searches thresholds among observed training values using the
same split criterion as `SplitBest`. Set `weight_is_fixed` on `c` to preserve a
specified threshold. This is a local split search; it does not guarantee a
globally optimal threshold inside a larger Boolean expression.
