"""Cài đặt giữ qua các lần mở Blender (phím tắt, chống dính), lưu ở CONFIG/uv_shell_kit.json. Env UVSK_SETTINGS để đổi chỗ khi test."""

import json
import os

import bpy

_data = None


def _path():
    return os.environ.get("UVSK_SETTINGS") or os.path.join(bpy.utils.user_resource('CONFIG'), "uv_shell_kit.json")


def _read(path):
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def other(name):
    """Đọc file cài đặt của addon khác trong cùng thư mục."""
    return _read(os.path.join(bpy.utils.user_resource('CONFIG'), name))


def load():
    global _data
    _data = _read(_path())


def get(key, default=None):
    if _data is None:
        load()
    return _data.get(key, default)


def put(key, value):
    if _data is None:
        load()
    _data[key] = value
    try:
        path = _path()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(_data, f, indent=1, ensure_ascii=False)
    except OSError as ex:
        print("UV Shell Kit: không lưu được cài đặt:", ex)
