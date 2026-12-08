"""The error for a command that cannot run as asked.

The command line prints its message and exits with status 1, without a
traceback: the user can fix the cause (a wrong folder, a port in use, a bad
config value). ConfigError, for the config file, is one kind of it.
"""


class UsageError(Exception):
    """A problem the user can fix; the message says what is wrong."""
