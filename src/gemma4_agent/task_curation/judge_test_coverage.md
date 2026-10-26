Check whether the assertions actually enforce the requested behavior. A required
property is not covered if its assertion is skipped when the property is absent,
unless that absence is explicitly allowed by the issue or an existing public
contract. For example, a mandatory version in a header must not be checked only
when a version lookup returns a truthy value. Explain the concrete uncovered case;
do not assume that case occurs in the installed environment.

For mocked filesystem or process failures, distinguish the requested operation
from one implementation's path spelling, staging directory name, or sequence of
calls. Consider an alternative that preserves the requested behavior and public
compatibility but uses another valid layout. Check whether the mock would still
exercise the intended failure and whether the assertions would distinguish success
from silently bypassing the operation. Trace the actual mock logic, including path
normalization, before claiming it covers every alternative. Do not invent runtime
observations or automatically reject all private helpers or exact assertions.
