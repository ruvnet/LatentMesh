import unittest
from unittest.mock import patch

from fresh_data import eligible, normalized


def fact(qid, label, answer, number, aliases=(), object_id=None):
    return dict(
        fact_id=str(number),
        entity0=[label],
        entity0_alias=list(aliases),
        entity0_uri="http://www.wikidata.org/entity/" + qid,
        entity1=[answer],
        entity1_uri="http://www.wikidata.org/entity/"
        + (object_id or f"Q{number + 701}"),
        predicate_uri="http://www.wikidata.org/prop/direct/P103",
        prompt1=label + " speaks",
    )


class FreshSubjectsTests(unittest.TestCase):
    @patch("fresh_data.token_info", return_value={"ids": [1, 2], "gold": 7, "pos": 0})
    def test_filters_aliases_identity_shared_labels_and_ambiguous_answers(
        self, _token_info
    ):
        facts = [
            fact("Q1", "Fresh Name", "French", 1, ("Prïor-Name",)),
            fact("Q2", "Unseen Alias", "German", 2),
            fact("Q3", "First Twin", "English", 3, ("Shared Twin",)),
            fact("Q4", "Second Twin", "Italian", 4, ("Shared-Twin",)),
            fact("Q5", "Ambiguous", "German", 5),
            fact("Q5", "Ambiguous", "English", 6),
            fact("Q6", "Mentions French", "French", 7),
            fact("Q7", "Valid", "Portuguese", 8),
        ]
        rows = eligible(facts, {normalized("Prior Name")}, {"Q2"}, [None, None])
        ids = {r["subject_id"] for r in rows}
        self.assertIn("Q7", ids)
        self.assertEqual(len(ids & {"Q3", "Q4"}), 1)
        self.assertEqual(len(rows), 2)
        self.assertEqual(
            rows,
            eligible(
                list(reversed(facts)), {normalized("Prior Name")}, {"Q2"}, [None, None]
            ),
        )
        self.assertTrue(all(r["case"] < 0 for r in rows))

    @patch("fresh_data.token_info")
    def test_both_tokenizers_must_admit_the_exact_answer(self, mock):
        mock.side_effect = [{"ids": [1], "gold": 2, "pos": 0}, None]
        self.assertEqual(
            eligible(
                [fact("Q7", "Valid", "Portuguese", 7)], set(), set(), [None, None]
            ),
            [],
        )


if __name__ == "__main__":
    unittest.main()
