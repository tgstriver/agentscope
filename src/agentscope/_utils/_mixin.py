# -*- coding: utf-8 -*-
"""AgentScope Mixin 模块

提供字典风格的属性访问 Mixin 类，使字典对象可以用点号语法访问键值。
"""


class DictMixin(dict):
    """字典 Mixin 类，支持属性式访问

    继承自 dict，允许使用 `obj.key` 的方式访问字典中的值，
    等价于 `obj['key']`。

    Examples:
        >>> class Config(DictMixin):
        ...     pass
        >>> config = Config({"name": "test", "value": 123})
        >>> config.name  # 属性访问
        'test'
        >>> config.value = 456  # 属性赋值
        >>> config
        {'name': 'test', 'value': 456}
    """

    # 将属性设置映射到字典设置
    __setattr__ = dict.__setitem__
    # 将属性获取映射到字典获取
    __getattr__ = dict.__getitem__
