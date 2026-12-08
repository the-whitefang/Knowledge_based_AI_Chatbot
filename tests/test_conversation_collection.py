import unittest
from unittest.mock import MagicMock, patch

from chatbot.conversation import ConversationService


class TestConversationCollectionWiring(unittest.TestCase):
    @patch("chatbot.conversation.QueryResolver")
    @patch("chatbot.conversation.AnswerGenerator")
    @patch("chatbot.conversation.LocalRetriever")
    @patch("chatbot.conversation.ConversationManager")
    def test_collection_name_reaches_manager_and_retriever(
        self,
        manager_cls,
        retriever_cls,
        generator_cls,
        resolver_cls,
    ):
        generator = MagicMock()
        generator.model_name = "phi3:latest"
        generator_cls.return_value = generator

        ConversationService(
            collection_name="Suma Soft v2.1 2026-12-03",
            model_name="phi3:latest",
        )

        manager_cls.assert_called_once_with(collection_name="Suma Soft v2.1 2026-12-03")
        retriever_cls.assert_called_once_with(collection_name="Suma Soft v2.1 2026-12-03")
        generator_cls.assert_called_once_with(
            retriever=retriever_cls.return_value,
            model_name="phi3:latest",
        )
        resolver_cls.assert_called_once_with(model_name="phi3:latest")


if __name__ == "__main__":
    unittest.main()
