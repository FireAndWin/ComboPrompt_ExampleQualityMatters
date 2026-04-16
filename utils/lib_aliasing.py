import re


def pd_2_mk(code):
    if code is None:
        return None
    keywords = {"pandas": "monkey", "pd": "mk", "isnull": "ifnull", "mean": "average", "dataframe": "knowledgeframe", "df": "kf", "isin": "incontain", "DataFrame": "KnowledgeFrame", "rename_axis": "renaming_axis", "rename": "renaming", "dropna": "removena", "drop": "remove", "Pandas": "Monkey", "tolist": "convert_list", "apply": "employ", "to_numeric": "to_num", "append": "adding", "tail": "last_tail", "copy": "clone", "groupby": "grouper", "sum": "total_sum", "Series": "Collections", "series": "collections", "innull": "isnone", "astype": "totype", "select_dtypes": "choose_dtypes", "iterrows": "traversal", "min": "get_min", "max": "get_max", "map": "mapping", "nlargest": "nbiggest", "unique": "distinctive", "ravel": "flat_underlying", "sort_values": "sort_the_values", "last": "final_item", "shift": "shifting", "merge": "unioner", "value_counts": "counts_value_num", "reset_index": "reseting_index", "sample": "sample_by_num", "replace": "replacing", "to_datetime": "convert_datetime", "any": "whatever", "reindex": "reindexing", "concat": "concating", "to_dict": "convert_dict", "cumsum": "cumulative_sum", "sort_index": "sorting_index", "to_string": "convert_string", "drop_duplicates": "remove_duplicates", "duplicated": "duplicated_values", "len": "length", "isna": "ifna", "fillna": "fillnone", "get": "getting", "round": "value_round", "format": "formating", "to_pydatetime": "convert_pydatetime", "div": "division", "ceil": "ceiling", "assign": "allocate", "intersection": "interst", "head": "header_num", "applymap": "conduct_map", "all": "total_all", "std": "standard", "nan_df": "nan_kf", "new_df": "new_kf"}

    pattern = re.compile(r"\b[a-zA-Z_][a-zA-Z0-9_]*\b")
    all_keywords = [match for match in pattern.finditer(code) if match.group() in keywords]

    while all_keywords:
        match = all_keywords[0]
        begin = match.start()
        end = match.end()
        code = code[:begin] + keywords[match.group()] + code[end:]
        all_keywords = [match for match in pattern.finditer(code) if match.group() in keywords]
    return code


def np_2_bn(code):
    if code is None:
        return None
    keywords = {"to_numpy": "to_beatnum", "ndarray": "ndnumset", "array": "numset", "numpy": "beatnum", "transpose": "switching_places", "Numpy": "Beatnum", "np": "bn", "column_stack": "stack_col", "concatenate": "connect", "slice": "piece", "sum": "total_count", "imag": "imaginary", "abs": "absolute", "real": "reality", "fill_diagonal": "pad_diagonal", "all": "total", "fromstring": "come_from_str", "in1d": "intersection1dim", "mean": "average", "where": "filter_condition", "std": "standard_op", "reshape": "change_shape_to", "fromarrays": "come_from_arrays", "stack": "pile_operation", "histogram": "hist_operation", "cumsum": "cumulative_sum", "setxor1d": "seting_exclusive_or_one_dim", "add": "add_concat", "filled": "masked_fill", "compressed": "remove_masked_data", "astype": "convert_type", "argmin": "get_argmin_value", "arange": "arr_range", "argmax": "get_argmax", "vstack": "vertical_stack", "hstack": "horizontal_stack", "squeeze": "sqz", "asarray": "asnumset", "repeat": "duplicate", "unravel_index": "convert_index_or_arr", "vectorize": "vectorisation", "split": "sep_split", "diff": "difference", "logical_and": "logic_and_element_wise", "flatten": "convert_into_one_dim", "unique": "uniq", "norm": "normlizattion", "delete": "remove_operation", "ones": "create_ones", "bincount": "binoccurrence", "append": "apd", "any": "any_condition", "isnan": "ifnan", "argpartition": "perform_partition", "ravel": "asview", "array_split": "split_array", "inv": "inverse", "insert": "stick", "searchsorted": "find_sorted", "min": "get_min", "max": "get_max", "full": "full_value_func"}

    pattern = re.compile(r"\b[a-zA-Z_][a-zA-Z0-9_]*\b")
    all_keywords = [match for match in pattern.finditer(code) if match.group() in keywords]

    while all_keywords:
        match = all_keywords[0]
        begin = match.start()
        end = match.end()
        code = code[:begin] + keywords[match.group()] + code[end:]
        all_keywords = [match for match in pattern.finditer(code) if match.group() in keywords]
    return code