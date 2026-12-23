import unittest

from memory_lab.retrieval.semantic import dense_rank, fuse_rank


def synthetic_encoder(question, vectors):
    def encode(texts):
        assert isinstance(texts, list)
        result = []
        for text in texts:
            assert isinstance(text, str)
            if text.endswith(question):
                assert text[:-len(question)].strip(), 'Missing BGE query prefix'
                text = question
            result.append(list(vectors[text]))
        return result

    return encode


class DenseRankTests(unittest.TestCase):
    def test_synonym_beats_keyword_overlap(self):
        question = 'Where can I repair my automobile?'
        documents = {'a': 'Automobile insurance', 'b': 'Car mechanic nearby'}
        encode = synthetic_encoder(question, {
            question: [1.0, 0.0],
            'Automobile insurance': [0.6, 0.8],
            'Car mechanic nearby': [1.0, 0.0],
        })
        self.assertEqual(dense_rank(question, documents, encode), ['b', 'a'])

    def test_empty_scope_skips_encoder(self):
        def encode(texts):
            self.fail('Empty scope must not call encode')

        self.assertEqual(dense_rank('Any news?', {}, encode), [])

    def test_reused_ids_do_not_reuse_previous_texts(self):
        vectors = {
            'A pet?': [1.0, 0.0], 'Cat': [1.0, 0.0], 'Brick': [0.0, -1.0],
            'A fruit?': [0.0, 1.0], 'Stone': [0.0, -1.0], 'Plum': [0.0, 1.0],
        }
        first = {'x': 'Cat', 'y': 'Brick', 'old': 'Brick'}
        second = {'x': 'Stone', 'y': 'Plum'}
        self.assertEqual(dense_rank('A pet?', first, synthetic_encoder('A pet?', vectors)),
                         ['x', 'old', 'y'])
        self.assertEqual(dense_rank('A fruit?', second, synthetic_encoder('A fruit?', vectors)),
                         ['y', 'x'])

    def test_ties_sort_by_message_id(self):
        documents = {'z': 'Red', 'a': 'Blue', 'm': 'Green'}
        self.assertEqual(dense_rank('Color?', documents, lambda texts: [[1.0] for _ in texts]),
                         ['a', 'm', 'z'])

    def test_invalid_query_or_document_vector(self):
        question = 'Which shape?'
        for target in (question, 'Circle'):
            for invalid in ([], [1.0], [1.0, 2.0, 3.0], [0.0, 0.0],
                            [float('nan'), 1.0], [1.0, float('inf')],
                            [float('-inf'), 1.0]):
                with self.subTest(target=target, vector=invalid):
                    vectors = {question: [1.0, 0.0], 'Circle': [0.0, 1.0]}
                    vectors[target] = invalid
                    with self.assertRaises(ValueError):
                        dense_rank(question, {'s': 'Circle'}, synthetic_encoder(question, vectors))

    def test_wrong_vector_count(self):
        for delta in (-1, 1):
            with self.subTest(delta=delta):
                def encode(texts):
                    return [[1.0, 0.0] for _ in range(len(texts) + delta)]

                with self.assertRaises(ValueError):
                    dense_rank('Where?', {'p': 'Paris', 'q': 'Rome'}, encode)


class FuseRankTests(unittest.TestCase):
    def test_equal_weight_and_cross_order_deduplication(self):
        orders = [['a', 'b'], ['b', 'c']]
        for routes in (orders, orders[::-1]):
            self.assertEqual(fuse_rank(routes), ['b', 'a', 'c'])

    def test_reciprocal_ranks_break_equal_rank_sums(self):
        # Ranks (1, 3) have a larger reciprocal sum than (2, 2) for any RRF offset.
        orders = [['z', 'a', 'c'], ['d', 'a', 'z']]
        self.assertEqual(fuse_rank(orders, limit=2), ['z', 'a'])

    def test_duplicate_in_one_order_is_invalid_even_beyond_limit(self):
        with self.assertRaises(ValueError):
            fuse_rank([['x'], ['a', 'b', 'a']], limit=1)

    def test_stable_truncation_after_fusion(self):
        orders = [['x', 'b', 'a'], ['y', 'a', 'b']]
        full = fuse_rank(orders)
        self.assertEqual(set(full[:2]), {'a', 'b'})
        for _ in range(3):
            self.assertEqual(fuse_rank(orders, limit=1), full[:1])

    def test_default_limit(self):
        order = [str(i) for i in range(12)]
        self.assertEqual(fuse_rank([order]), order[:10])
