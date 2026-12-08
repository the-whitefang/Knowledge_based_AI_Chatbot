import unittest

from chatbot.importer import get_or_create_collection


class RecordingSession:
    def __init__(self):
        self.added = []
        self.commits = 0

    def scalar(self, _statement):
        return None

    def add(self, value):
        self.added.append(value)

    def commit(self):
        self.commits += 1

    def refresh(self, _value):
        pass


class TestImporterDryRun(unittest.TestCase):
    def test_missing_collection_is_transient_during_dry_run(self):
        session = RecordingSession()

        collection, error = get_or_create_collection(
            session=session,
            collection_name="Suma Soft v2 Dry Run",
            dry_run=True,
        )

        self.assertIsNone(error)
        self.assertEqual(collection.name, "Suma Soft v2 Dry Run")
        self.assertEqual(session.added, [])
        self.assertEqual(session.commits, 0)


if __name__ == "__main__":
    unittest.main()
