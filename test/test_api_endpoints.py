import unittest

from pydantic import TypeAdapter, ValidationError

from modules.api import endpoints, models


class TestAPIEnumerators(unittest.TestCase):
    def test_schedulers_list_concrete_entries(self):
        schedulers = endpoints.get_schedulers()
        names = {scheduler['name'] for scheduler in schedulers}
        self.assertIn('Euler', names)
        self.assertEqual([scheduler['name'] for scheduler in schedulers if scheduler['cls'] is None], [])
        self.assertEqual(names & {'Default', '── Euler ──', 'Same as primary'}, set())

    def test_schedulers_match_response_model(self):
        schedulers = endpoints.get_schedulers()
        try:
            TypeAdapter(list[models.ItemScheduler]).validate_python(schedulers)
        except ValidationError as error:
            self.fail(f'Invalid scheduler response: {error}')


if __name__ == '__main__':
    unittest.main()
