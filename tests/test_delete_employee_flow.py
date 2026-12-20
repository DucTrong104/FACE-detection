"""
Unit tests cho luồng Xóa nhân viên từ Menu chính (start.py).
"""

import contextlib
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from start import delete_employee_record


class TestDeleteEmployeeFlow(unittest.TestCase):
    def test_delete_existing_employee_vectors_and_images(self):
        store = MagicMock()
        store.get_employee_points.return_value = [{"id": "p1"}, {"id": "p2"}]
        store.delete_employee.return_value = 2
        img_deleter = MagicMock(return_value=True)

        deleted_vectors, deleted_imgs = delete_employee_record(
            "emp01",
            store_factory=lambda: store,
            image_deleter=img_deleter,
            lock_factory=contextlib.nullcontext,
        )

        self.assertEqual(deleted_vectors, 2)
        self.assertTrue(deleted_imgs)
        store.initialize.assert_called_once()
        store.get_employee_points.assert_called_once_with("EMP01")
        store.delete_employee.assert_called_once_with("EMP01")
        store.close.assert_called_once()
        img_deleter.assert_called_once_with("EMP01")

    def test_delete_nonexistent_employee_raises_lookup_error(self):
        store = MagicMock()
        store.get_employee_points.return_value = []
        img_deleter = MagicMock(return_value=False)

        with self.assertRaises(LookupError):
            delete_employee_record(
                "EMP999",
                store_factory=lambda: store,
                image_deleter=img_deleter,
                lock_factory=contextlib.nullcontext,
            )

        store.delete_employee.assert_not_called()
        store.close.assert_called_once()

    def test_delete_invalid_employee_id_rejected(self):
        store = MagicMock()
        img_deleter = MagicMock()

        with self.assertRaises(ValueError):
            delete_employee_record(
                "   ",
                store_factory=lambda: store,
                image_deleter=img_deleter,
                lock_factory=contextlib.nullcontext,
            )

        store.initialize.assert_not_called()
        img_deleter.assert_not_called()

    def test_store_closed_even_when_delete_raises(self):
        store = MagicMock()
        store.get_employee_points.return_value = [{"id": "p1"}]
        store.delete_employee.side_effect = RuntimeError("qdrant delete failed")

        with self.assertRaises(RuntimeError):
            delete_employee_record(
                "EMP01",
                store_factory=lambda: store,
                image_deleter=MagicMock(return_value=False),
                lock_factory=contextlib.nullcontext,
            )

        store.close.assert_called_once()

    def test_delete_orphaned_image_dir_only(self):
        store = MagicMock()
        store.get_employee_points.return_value = []
        img_deleter = MagicMock(return_value=True)

        deleted_vectors, deleted_imgs = delete_employee_record(
            "EMP02",
            store_factory=lambda: store,
            image_deleter=img_deleter,
            lock_factory=contextlib.nullcontext,
        )

        self.assertEqual(deleted_vectors, 0)
        self.assertTrue(deleted_imgs)
        store.delete_employee.assert_not_called()
        store.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
