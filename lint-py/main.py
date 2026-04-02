import unittest

def connection_to_database():
    # Simulate a connection to a database
    print('[Connection to database established]')

def disconnect_from_database(db):
    # Simulate disconnecting from a database
    print('[Connection to database closed] {}'.format(db))

class User:
    username = ""
    active = False

    def __init__(self, db, username):
        self.username = username

    def set_active(self):
        self.active = True

class TestUser(unittest.TestCase):
    def test_user_default_inactive(self):
        db = connection_to_database()
        dicoding = User(db, 'dicoding')
        self.assertFalse(dicoding.active)
        disconnect_from_database(db)

    def test_user_set_active(self):
        db = connection_to_database()
        dicoding = User(db, 'dicoding')
        dicoding.set_active()
        self.assertTrue(dicoding.active)
        disconnect_from_database(db)


if __name__ == '__main__':
    unittest.main()