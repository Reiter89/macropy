# MacroPy development

MacroPy is a private, standalone economic research package. Use Python 3.12,
pip/venv and the src layout. Keep configuration as plain Python dictionaries.
Core calculations must not import plotting or application modules.
Do not introduce dependencies on sibling applications or shared databases.
Preserve provider rate limits, cache keys and numerical conventions unless the
user requests a change. Never inspect or print private datasets unnecessarily.
Use synthetic fixtures, offline network-blocked tests and numerical tolerances.
Use logging.getLogger(__name__); library imports must not configure file logging.
Do not commit or push without user authorization.
