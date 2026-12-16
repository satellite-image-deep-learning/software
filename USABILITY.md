# Software usability

**Can a new user install the software and complete a typical task today?**

Each rating covers the workflow named in [USABILITY.csv](USABILITY.csv). An LLM reviewed documentation, dependency files, licences and available maintenance evidence. We did not install or run the projects. A green rating is an assessment of the published instructions, not a guarantee.

| Rating | What it takes |
| --- | --- |
| 🟢 Ready to try | Clear setup and a worked example or usage guide. Required dependencies and inputs are available, the code has a recognised open-source licence, and there is evidence of compatibility with a supported environment. The task needs no account or payment. |
| 🟡 Extra steps or uncertainty | A plausible route exists, but setup is incomplete, compatibility is uncertain, or access requires registration, a key or payment. Missing, conflicting or restrictive licence terms also cap a project at yellow. |
| 🔴 Blocked | A confirmed obstacle prevents the task and there is no documented viable workaround for it. Examples include a retired service, unavailable required weights or an installation failure across supported environments. |
| Unmarked | Unassessed, insufficient evidence to judge, or outside scope, such as an article or specification. |

For new links, follow the [contributor assessment prompt](CONTRIBUTING.md#prompt-to-copy).

## Applying the rubric

1. Choose a representative task from the README. Check the installation route, runtime or host version, dependencies, example and any data, models or credentials needed. A script can qualify without packaging. Exact version pins are optional if compatible dependencies are clear.
2. Check the licence and look for current support in releases, source changes, tests and issue reports. Investigate archives, two years of inactivity, obsolete runtimes and failing tests. Age alone does not determine the colour.
3. Check alternatives before assigning red. A documented local route can qualify for green even when an optional cloud service requires a key. For a QGIS plugin, check the supported QGIS range and any extra packages. For an agent, distinguish the model provider from services the agent must call.
4. Record the task, setup, key dependencies, licence, relevant activity, reasoning, sources and review date in the CSV. Link to the inspected revision. Use the README URL as the entry identifier even if GitHub redirects it.

Put the colour before the project name. Leave green entries without a rating comment. For yellow and red, append a specific 3–10 word explanation in italics, such as *Requires a Mapbox access token.* Keep the full reasoning in the CSV.
