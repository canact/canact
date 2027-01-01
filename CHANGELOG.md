# Changelog

release-please writes version headings from conventional commit
titles on `main`. Do not keep an Unreleased section.

## [0.16.0](https://github.com/canact/canact/compare/v0.15.0...v0.16.0) (2027-01-01)


### Features

* score tool_calling from three identical draws ([#554](https://github.com/canact/canact/issues/554)) ([9fa47b0](https://github.com/canact/canact/commit/9fa47b062d526787e3032c58a995c636a9fa8e7a))


### Bug Fixes

* count a malformed tool call and strip control characters from its name ([#555](https://github.com/canact/canact/issues/555)) ([e9eca67](https://github.com/canact/canact/commit/e9eca6723f892aa1d3e9ac899e018ae08fad537b))
* count a real XML tool call on restraint and the XML probe ([#553](https://github.com/canact/canact/issues/553)) ([a1422a5](https://github.com/canact/canact/commit/a1422a54f286dbc529d930f7d85caecf9c21778d))
* keep a sibling tool call open when one call ends ([#557](https://github.com/canact/canact/issues/557)) ([d3946b4](https://github.com/canact/canact/commit/d3946b43d3d93b1f243a89988d325f63dcecb0b0))
* score tool restraint for XML calls and caller tools ([#550](https://github.com/canact/canact/issues/550)) ([8fea4db](https://github.com/canact/canact/commit/8fea4db995f05b9c41ae582a628f40398c399ded))

## [0.15.0](https://github.com/canact/canact/compare/v0.14.0...v0.15.0) (2026-12-31)


### Features

* grade tool restraint and lock concurrent cache writes ([#538](https://github.com/canact/canact/issues/538)) ([0bec5a2](https://github.com/canact/canact/commit/0bec5a255150e6aab9a82c2b1e4942361073549c))
* put encodeLoss on the host-policy JSON card ([#534](https://github.com/canact/canact/issues/534)) ([1b94e83](https://github.com/canact/canact/commit/1b94e835ada5f23543a0dbd21e20cafb954a876a))


### Bug Fixes

* **cli:** name the profile id when proxy refuses a catalog ([#540](https://github.com/canact/canact/issues/540)) ([b1a3902](https://github.com/canact/canact/commit/b1a3902417e5bbf665f673087e4822ec4606a0f4))
* honor LOCALAPPDATA for the default probe cache ([#541](https://github.com/canact/canact/issues/541)) ([7056f49](https://github.com/canact/canact/commit/7056f49fa6d32d2f231b083847d47722192195e1))
* name MCP schema keys the way the JSON card does ([#543](https://github.com/canact/canact/issues/543)) ([0b2cebb](https://github.com/canact/canact/commit/0b2cebb1efe7c85b588c24f52af015b8f5507b01))
* pin wiremux 0.12.10 ([#533](https://github.com/canact/canact/issues/533)) ([3cc48da](https://github.com/canact/canact/commit/3cc48da92cca1200a07a2fb2485c7f8474e28aa6))
* pin wiremux 0.12.9 ([#531](https://github.com/canact/canact/issues/531)) ([dd45b8d](https://github.com/canact/canact/commit/dd45b8d55ecf911f24efd12ee7267f6e0fd9cef4))
* print vision and advertised context on cache list ([#544](https://github.com/canact/canact/issues/544)) ([f8ddb3c](https://github.com/canact/canact/commit/f8ddb3cea9e5053e9fb030edc8507aa4451d9f06))
* reuse advertised cache rows when --no-vision is set ([#539](https://github.com/canact/canact/issues/539)) ([9bbc0af](https://github.com/canact/canact/commit/9bbc0af00a65377f6dbcfd6167423cfe186c0101))

## [0.14.0](https://github.com/canact/canact/compare/v0.13.1...v0.14.0) (2026-12-28)


### Features

* start the proxy only after tools work ([#527](https://github.com/canact/canact/issues/527)) ([3f49686](https://github.com/canact/canact/commit/3f496861d26ffef80f2b2e9a5272a275325d17d7))


### Bug Fixes

* do not cache a non-tool probe failure ([#519](https://github.com/canact/canact/issues/519)) ([401174f](https://github.com/canact/canact/commit/401174f933c532346ea32065fd1bb8a96ab2b10f))
* do not spend another model or catalog call ([#520](https://github.com/canact/canact/issues/520)) ([c91af39](https://github.com/canact/canact/commit/c91af3988e3d1970aa9d6c167681e466687fa4ff))
* drop a cached non-tool tools score ([#522](https://github.com/canact/canact/issues/522)) ([48c282b](https://github.com/canact/canact/commit/48c282b28845ffcd9fce3f546afb17c9bae55766))
* keep host encode loss on probe results ([#510](https://github.com/canact/canact/issues/510)) ([4749f92](https://github.com/canact/canact/commit/4749f928397c638df183fcb398347b2e15f6771a))
* name the profile when the proxy will not listen ([#528](https://github.com/canact/canact/issues/528)) ([09c8e55](https://github.com/canact/canact/commit/09c8e55ba6e5b75ed8d6f5377ed0ebac72838e07))
* pin wiremux 0.12.7 ([#525](https://github.com/canact/canact/issues/525)) ([06b6700](https://github.com/canact/canact/commit/06b6700c9c7c2d8dab3d3ecd0120ea2725c9611e)), refs [#523](https://github.com/canact/canact/issues/523)
* pin wiremux 0.12.8 ([#529](https://github.com/canact/canact/issues/529)) ([b2809a8](https://github.com/canact/canact/commit/b2809a8fa822af65898c80806ec02e2d97f67dda))

## [0.13.1](https://github.com/canact/canact/compare/v0.13.0...v0.13.1) (2026-12-27)


### Bug Fixes

* do not reuse a vision cache row for an explicit no ([#506](https://github.com/canact/canact/issues/506)) ([2463300](https://github.com/canact/canact/commit/2463300262c667a2845f11171366265bebf78cb2))
* keep probe encode loss and add an opt-in cache breakpoint ([#502](https://github.com/canact/canact/issues/502)) ([9be3b35](https://github.com/canact/canact/commit/9be3b3540cff28967e36b5125576056eac5e5c26))
* read catalog windows and rows the runtime parsers drop ([#496](https://github.com/canact/canact/issues/496)) ([21a5938](https://github.com/canact/canact/commit/21a59386346f33cc1ac3a650a21e11fa1df3097e))
* reuse the single-model catalog list ([#498](https://github.com/canact/canact/issues/498)) ([2e007a2](https://github.com/canact/canact/commit/2e007a2db6f5aa9b5b54e0262eba03afde0f1566))

## [0.13.0](https://github.com/canact/canact/compare/v0.12.14...v0.13.0) (2026-12-25)


### Features

* parse catalog JSON on the runtime feature ([#487](https://github.com/canact/canact/issues/487)) ([62e8bb9](https://github.com/canact/canact/commit/62e8bb9e39ed43300887fcdf41f98a4ad583c8dc))

## [0.12.14](https://github.com/canact/canact/compare/v0.12.13...v0.12.14) (2026-12-24)


### Bug Fixes

* consume wiremux 0.12.0 ([#481](https://github.com/canact/canact/issues/481)) ([6f6a879](https://github.com/canact/canact/commit/6f6a879d3ce21066a8ecd791a3257bd308730a73)), refs [#478](https://github.com/canact/canact/issues/478) [#479](https://github.com/canact/canact/issues/479)
* reject a letter glued onto the protocol token ([#485](https://github.com/canact/canact/issues/485)) ([6f118e7](https://github.com/canact/canact/commit/6f118e7fde6c9936d38bc8d27501f78950cf3fda))

## [0.12.13](https://github.com/canact/canact/compare/v0.12.12...v0.12.13) (2026-12-13)


### Bug Fixes

* consume wiremux 0.11.19 ([#465](https://github.com/canact/canact/issues/465)) ([e55ed0a](https://github.com/canact/canact/commit/e55ed0aaa2eaab531b031145d48f0e2ce8aa3474))
* consume wiremux 0.11.20 ([#471](https://github.com/canact/canact/issues/471)) ([40e7ca4](https://github.com/canact/canact/commit/40e7ca4d75b3f35077a64ffa53c9dca7029be889))
* consume wiremux 0.11.21 ([#476](https://github.com/canact/canact/issues/476)) ([a350702](https://github.com/canact/canact/commit/a3507026fcbf922c48ce74a29f922ebf840eb234))
* keep a skipped probe and name an expired cache card ([#473](https://github.com/canact/canact/issues/473)) ([75c6ab3](https://github.com/canact/canact/commit/75c6ab3b8bbb4659dd9387feb92b53843a496ad3))
* name an expired export and an unmeasured score ([#474](https://github.com/canact/canact/issues/474)) ([d166ef1](https://github.com/canact/canact/commit/d166ef1c36973ddda7d75d98d1f2e302278fa1a2))
* omit a ladder format that was not measured ([#475](https://github.com/canact/canact/issues/475)) ([44dae97](https://github.com/canact/canact/commit/44dae97912f017f652a24ab84d1f8555961ae6c7))
* reject a glued protocol fact and re-probe faithfulness ([#472](https://github.com/canact/canact/issues/472)) ([55fc49b](https://github.com/canact/canact/commit/55fc49b8f6ed3d51f789956b15a90504e1e27dba))

## [0.12.12](https://github.com/canact/canact/compare/v0.12.11...v0.12.12) (2026-12-12)


### Bug Fixes

* keep a sentence period from gluing the warehouse code ([#464](https://github.com/canact/canact/issues/464)) ([6790a66](https://github.com/canact/canact/commit/6790a6622d02c4e91cb8edb8b43caad5fa07a1bf))
* keep ladder recall and reject dotted prefixes ([#462](https://github.com/canact/canact/issues/462)) ([6966e70](https://github.com/canact/canact/commit/6966e7007d9a244532cd14a90261a70d369372a3))

## [0.12.11](https://github.com/canact/canact/compare/v0.12.10...v0.12.11) (2026-12-01)


### Bug Fixes

* drop the yanked async-executor 1.14.0 ([#458](https://github.com/canact/canact/issues/458)) ([02f426f](https://github.com/canact/canact/commit/02f426f5fb75c90428cb9cfaed89c0fa2f581a9a))
* keep duration units and refusal clauses on the graded fact ([#456](https://github.com/canact/canact/issues/456)) ([fb9b95c](https://github.com/canact/canact/commit/fb9b95cf6ef85656d737f1f139b635ea62bc9401)), closes [#452](https://github.com/canact/canact/issues/452) [#453](https://github.com/canact/canact/issues/453) [#454](https://github.com/canact/canact/issues/454) [#455](https://github.com/canact/canact/issues/455)
* score duration units and secret-code bounds as one family ([#459](https://github.com/canact/canact/issues/459)) ([4789303](https://github.com/canact/canact/commit/47893034aeee3bf800cadd83af90a268c9124c35))

## [0.12.10](https://github.com/canact/canact/compare/v0.12.9...v0.12.10) (2026-12-01)


### Bug Fixes

* consume wiremux 0.11.16 ([#439](https://github.com/canact/canact/issues/439)) ([da70cc5](https://github.com/canact/canact/commit/da70cc50e06d8facee45d3292d9f6e27191760f4))
* grade the live heartbeat unit and a later secret-code number ([#450](https://github.com/canact/canact/issues/450)) ([ef9b400](https://github.com/canact/canact/commit/ef9b400d2457394be8491c2cc17f17bb4abf0ba6))
* keep an empty token-efficiency count ([#441](https://github.com/canact/canact/issues/441)) ([041c85e](https://github.com/canact/canact/commit/041c85e692d2ea79c5c011b7e0afe2ca2c277589))
* reject 1750m as the planted millisecond timeout ([#443](https://github.com/canact/canact/issues/443)) ([3dbb735](https://github.com/canact/canact/commit/3dbb735d2b776940a3d209f5c8bd677cc252731a))
* reject a longer secret code as a full recall ([#445](https://github.com/canact/canact/issues/445)) ([de08be1](https://github.com/canact/canact/commit/de08be143cf33a53952f02bee0a1dd5edb7b99eb))
* require a whole port and version in context recall ([#444](https://github.com/canact/canact/issues/444)) ([c610722](https://github.com/canact/canact/commit/c6107224dc62dd50fa0828dd5203457fb8584afa))
* score an empty edits array as Weak ([#442](https://github.com/canact/canact/issues/442)) ([66fd98c](https://github.com/canact/canact/commit/66fd98c1a4d5cfee4d4dd33bec1b2dc375101d7c))
* skip a failed constraint probe in the matrix ([#451](https://github.com/canact/canact/issues/451)) ([7a05963](https://github.com/canact/canact/commit/7a05963be4f3af88e3dd9f99d0c5273b16655279))

## [0.12.9](https://github.com/canact/canact/compare/v0.12.8...v0.12.9) (2026-11-27)


### Bug Fixes

* consume wiremux 0.11.15 ([#433](https://github.com/canact/canact/issues/433)) ([3165648](https://github.com/canact/canact/commit/316564821cf3a09d679b227e6bd67e4ac28e5969))
* keep local probe failures from looking like the model ([#435](https://github.com/canact/canact/issues/435)) ([09d2369](https://github.com/canact/canact/commit/09d2369fb29f090fcab8c27263ac974761367875))
* reject a blank name in a caller tools file ([#434](https://github.com/canact/canact/issues/434)) ([8f6e5ba](https://github.com/canact/canact/commit/8f6e5bafa54e765369f5e8359e0aa6e3f14b8e88))
* score a method call or attribute assignment as a body ([#430](https://github.com/canact/canact/issues/430)) ([c743f53](https://github.com/canact/canact/commit/c743f5376b50394dee085ffa9896d71687ba0ad0)), closes [#429](https://github.com/canact/canact/issues/429)
* score an affirmative vision read separately from a refusal ([#432](https://github.com/canact/canact/issues/432)) ([dfd2b7c](https://github.com/canact/canact/commit/dfd2b7cc7e40dd832cdb2ac462f3e6fb2ba22d3d))

## [0.12.8](https://github.com/canact/canact/compare/v0.12.7...v0.12.8) (2026-11-24)


### Bug Fixes

* score remaining statements and drop format marks ([#426](https://github.com/canact/canact/issues/426)) ([e671d4b](https://github.com/canact/canact/commit/e671d4b8a548105491b6c5f3e3e1cc8bfb519c87))
* stop false Strong edits and unmeasured card lines ([#428](https://github.com/canact/canact/issues/428)) ([da87e91](https://github.com/canact/canact/commit/da87e91ce7d9bbb776e9b579839222b9739e86ec))

## [0.12.7](https://github.com/canact/canact/compare/v0.12.6...v0.12.7) (2026-11-24)


### Bug Fixes

* count an augmented assignment and ignore a nested return ([#415](https://github.com/canact/canact/issues/415)) ([74134d4](https://github.com/canact/canact/commit/74134d422c70f88c70dd26cadb056e83ac4513a8))
* parse thousands separators and ignore a zero token count ([#421](https://github.com/canact/canact/issues/421)) ([9101239](https://github.com/canact/canact/commit/910123944443b8653455d5f938eb24c41f99b4d9))
* refuse a directory as the cache path ([#418](https://github.com/canact/canact/issues/418)) ([adb8fed](https://github.com/canact/canact/commit/adb8fede50a1eff413b700aa5e0ac6d802eef7ba))
* reject compact hour suffixes on planted millisecond facts ([#420](https://github.com/canact/canact/issues/420)) ([ac9a3c2](https://github.com/canact/canact/commit/ac9a3c2273b0b6e951ea7c34a74a4b4f8686003a))
* say what Overall counts in the probe table ([#419](https://github.com/canact/canact/issues/419)) ([8f3bdfd](https://github.com/canact/canact/commit/8f3bdfd4abe8c14e1072679b3ca2be3c4428386b))
* stop false Strong scores on split edits and glued Paris ([#417](https://github.com/canact/canact/issues/417)) ([fcf1b7d](https://github.com/canact/canact/commit/fcf1b7df91ece1d0958b5c9add08067b35d72772))

## [0.12.6](https://github.com/canact/canact/compare/v0.12.5...v0.12.6) (2026-11-23)


### Bug Fixes

* keep a tight return and a column-0 comment as code ([#412](https://github.com/canact/canact/issues/412)) ([1bd2c71](https://github.com/canact/canact/commit/1bd2c711e3026a0e5752b36fc797b8d4c22838ae))
* keep an English or truncated return below Strong ([#410](https://github.com/canact/canact/issues/410)) ([2d277db](https://github.com/canact/canact/commit/2d277dba5d1d6e1aa0d5355f3f5fb44b207ca44d)), closes [#404](https://github.com/canact/canact/issues/404)
* leave a tilde path unchanged when it climbs past home ([#408](https://github.com/canact/canact/issues/408)) ([af33c63](https://github.com/canact/canact/commit/af33c633c04bdf615fcdb5b1fa6e27b0fb684635))
* score ellipsis stubs, for-targets, and call order ([#411](https://github.com/canact/canact/issues/411)) ([9fb20d1](https://github.com/canact/canact/commit/9fb20d13a04b82a7d39d52f6a0cc98c9af8f4926))

## [0.12.5](https://github.com/canact/canact/compare/v0.12.4...v0.12.5) (2026-11-08)


### Bug Fixes

* consume wiremux 0.11.13 ([#400](https://github.com/canact/canact/issues/400)) ([3bfeb7b](https://github.com/canact/canact/commit/3bfeb7bcff0de42389dd5a66611b57a365349f1a))
* count a millisecond fact beside another seconds timeout ([#403](https://github.com/canact/canact/issues/403)) ([ba145e4](https://github.com/canact/canact/commit/ba145e432e283604c683742cd8cb4bdf56e602c2))
* keep a comma inside a parameter default ([#402](https://github.com/canact/canact/issues/402)) ([650e91e](https://github.com/canact/canact/commit/650e91e64049537c99f6b6dd84ca37d6a0195737))
* score a python word-operator return as a real body ([#401](https://github.com/canact/canact/issues/401)) ([3d77fcd](https://github.com/canact/canact/commit/3d77fcdaf96d6714228823f69c9a26e7b351a941))
* score a value ellipsis as an incomplete function ([#398](https://github.com/canact/canact/issues/398)) ([51bacbc](https://github.com/canact/canact/commit/51bacbc723461833a0f69013764e575a8cd850e9)), closes [#396](https://github.com/canact/canact/issues/396)

## [0.12.4](https://github.com/canact/canact/compare/v0.12.3...v0.12.4) (2026-11-07)


### Bug Fixes

* consume wiremux 0.11.10 ([#393](https://github.com/canact/canact/issues/393)) ([9919c1b](https://github.com/canact/canact/commit/9919c1b2ecb78f733c6843fb25131a1f7527be6d))
* consume wiremux 0.11.11 ([#395](https://github.com/canact/canact/issues/395)) ([0d545a3](https://github.com/canact/canact/commit/0d545a34fe11d717c2cff7067659898d11675f12))
* ignore a syntax mark that sits inside a string ([#391](https://github.com/canact/canact/issues/391)) ([19c2e14](https://github.com/canact/canact/commit/19c2e14f0adfb96fffe3d4e9c92e2e7c28a59bbb))
* reject MCP cheap together with full ([#394](https://github.com/canact/canact/issues/394)) ([bd7c832](https://github.com/canact/canact/commit/bd7c832a3f729786bf347e7080d330ea0180e705))

## [0.12.3](https://github.com/canact/canact/compare/v0.12.2...v0.12.3) (2026-10-25)


### Bug Fixes

* consume wiremux 0.11.9 and clear yanked tokio ([#385](https://github.com/canact/canact/issues/385)) ([1b0273a](https://github.com/canact/canact/commit/1b0273a973d06974fa49a882977da893e012dc2e))
* do not score an unanswered context ladder as a recall miss ([#388](https://github.com/canact/canact/issues/388)) ([cac6f06](https://github.com/canact/canact/commit/cac6f06827e3526ec24f0b63bd8d1c1cbadac8a5))
* score a hash inside a Python string as code ([#387](https://github.com/canact/canact/issues/387)) ([9ad7c4b](https://github.com/canact/canact/commit/9ad7c4b4d018b87e08f93cec499188d2f0ecbaf7))

## [0.12.2](https://github.com/canact/canact/compare/v0.12.1...v0.12.2) (2026-10-20)


### Bug Fixes

* close review gaps in the tool gate, cache, and MCP ([#381](https://github.com/canact/canact/issues/381)) ([9a89370](https://github.com/canact/canact/commit/9a893705b18da49d9d92cd4340dc7a8ae1e3423c))
* consume wiremux 0.11.7 ([#377](https://github.com/canact/canact/issues/377)) ([2901d1a](https://github.com/canact/canact/commit/2901d1a1a6740b5f6a18dc0778b3315c929cf5fb))
* do not exit 2 when tool probes did not complete ([#380](https://github.com/canact/canact/issues/380)) ([42e5d73](https://github.com/canact/canact/commit/42e5d73eae60ee82ab5696e82eaa761445cc0113))
* enlarge the vision probe image and patch quinn-proto ([#379](https://github.com/canact/canact/issues/379)) ([a4d417a](https://github.com/canact/canact/commit/a4d417ae097d482a3d617cdeb28b44976818fc8a))

## [0.12.1](https://github.com/canact/canact/compare/v0.12.0...v0.12.1) (2026-10-16)


### Bug Fixes

* consume wiremux 0.11.4 ([#370](https://github.com/canact/canact/issues/370)) ([6057c4e](https://github.com/canact/canact/commit/6057c4e9ee858435d620dc98fdb9242dd3c3bf5f))
* keep a streamed tool call open when another call ends ([#372](https://github.com/canact/canact/issues/372)) ([1cbd75e](https://github.com/canact/canact/commit/1cbd75e0b851233142c0999449b81e0b03337e60))
* persist the current grader epoch after cache migration ([#373](https://github.com/canact/canact/issues/373)) ([4f0ee67](https://github.com/canact/canact/commit/4f0ee67440edb89064e42d8672169c6337a35445))

## [0.12.0](https://github.com/canact/canact/compare/v0.11.0...v0.12.0) (2026-10-16)


### ⚠ BREAKING CHANGES

* ProbeCache put methods return Result.

### Bug Fixes

* cap the dry-run context ladder at the advertised prior ([#362](https://github.com/canact/canact/issues/362)) ([3e52e3b](https://github.com/canact/canact/commit/3e52e3b9b70dee9b7a43d1e5a45966f5edcf3104))
* consume wiremux 0.11.1 ([#357](https://github.com/canact/canact/issues/357)) ([d7eb074](https://github.com/canact/canact/commit/d7eb0740f71f2e88f7d43073dd7416d1c1e49ea2))
* consume wiremux 0.11.3 ([#367](https://github.com/canact/canact/issues/367)) ([9756569](https://github.com/canact/canact/commit/9756569596a3f2b04f6badd05ca5ee532dd1337e))
* describe the dry-run context ladder in probe help ([#363](https://github.com/canact/canact/issues/363)) ([3c07e1d](https://github.com/canact/canact/commit/3c07e1d54f8b655906c0712fe8a6c4467212830f))
* keep provider refusal text on probe results ([#368](https://github.com/canact/canact/issues/368)) ([618ba11](https://github.com/canact/canact/commit/618ba1198a0d94aabbd96ec31797f749c6ec07f1))
* reject a whitespace-only probe base URL ([#366](https://github.com/canact/canact/issues/366)) ([f22ea60](https://github.com/canact/canact/commit/f22ea605a8225022f229a622794c5ff71c0250ec))
* reject a whitespace-only probe model id ([#364](https://github.com/canact/canact/issues/364)) ([a024645](https://github.com/canact/canact/commit/a024645f914d5bc1679b6742576538f673b4e20b))
* reject a whitespace-only probe provider ([#365](https://github.com/canact/canact/issues/365)) ([6e917d1](https://github.com/canact/canact/commit/6e917d1def4f92234935fe090b56b057bc7e3ad9))
* reject control characters before cache persist ([#359](https://github.com/canact/canact/issues/359)) ([0ae968a](https://github.com/canact/canact/commit/0ae968ac618552a9b3d3b6e7d4472f0cb45594a0))

## [0.11.0](https://github.com/canact/canact/compare/v0.10.2...v0.11.0) (2026-10-11)


### ⚠ BREAKING CHANGES

* ProbeFinish is non_exhaustive. A match outside this crate must keep a wildcard arm.

### Features

* mark ProbeFinish non_exhaustive ([#346](https://github.com/canact/canact/issues/346)) ([96765c6](https://github.com/canact/canact/commit/96765c61263a23be68c5ac00a58781e0e4c0f21f)), closes [#345](https://github.com/canact/canact/issues/345)


### Bug Fixes

* consume wiremux 0.10.6 ([#350](https://github.com/canact/canact/issues/350)) ([baff29b](https://github.com/canact/canact/commit/baff29b3adc4713b346ccada1e359a3549f63872))
* consume wiremux 0.11.0 ([#352](https://github.com/canact/canact/issues/352)) ([9d6831d](https://github.com/canact/canact/commit/9d6831d667b7b2546ea2e31cea2f88d762f2f641))
* dry-run does not call an unparsed output cap measured ([#353](https://github.com/canact/canact/issues/353)) ([bcea882](https://github.com/canact/canact/commit/bcea8820ed799cf8986294722e0230c5fbbc88d4))
* dry-run rejects control characters in model and provider ([#354](https://github.com/canact/canact/issues/354)) ([4be3186](https://github.com/canact/canact/commit/4be318611f76ec7d59b153ba82defe0f38854093))
* share the grok-build cache card across its labels ([#349](https://github.com/canact/canact/issues/349)) ([06f30d9](https://github.com/canact/canact/commit/06f30d9f3b13c49fa3b6c65883610a9210c27d0d))
* treat Gemini MAX_TOKENS as a length cut ([#348](https://github.com/canact/canact/issues/348)) ([118cbb8](https://github.com/canact/canact/commit/118cbb8574c8d4fe0ad4513aba93a71b153d3e2d))

## [0.10.2](https://github.com/canact/canact/compare/v0.10.1...v0.10.2) (2026-10-08)


### Bug Fixes

* count a no-tools refusal as a completed Weak ([#337](https://github.com/canact/canact/issues/337)) ([0045b4f](https://github.com/canact/canact/commit/0045b4fba7b0b6bc1c4872fe06ef6bacf35e6770))
* count file_path when path is not a usable string ([#344](https://github.com/canact/canact/issues/344)) ([0aca0d7](https://github.com/canact/canact/commit/0aca0d78833731761ab70f37bfd840024834f6e2))
* keep a window floor and drop safety stops from cache ([#342](https://github.com/canact/canact/issues/342)) ([63cddb0](https://github.com/canact/canact/commit/63cddb0cdd046d65be96547785f9f2ce12958f93)), closes [#339](https://github.com/canact/canact/issues/339) [#340](https://github.com/canact/canact/issues/340)
* mark unmeasured matrix cells skipped ([#341](https://github.com/canact/canact/issues/341)) ([8f25931](https://github.com/canact/canact/commit/8f2593116c20ec8f87f52395ddf03be7a3a460c0))
* score code syntax delimiters on the stripped body ([#343](https://github.com/canact/canact/issues/343)) ([06ec823](https://github.com/canact/canact/commit/06ec823d07d853efcb9d97d189e896cf91066034))

## [0.10.1](https://github.com/canact/canact/compare/v0.10.0...v0.10.1) (2026-10-07)


### Bug Fixes

* consume wiremux 0.10.4 ([#335](https://github.com/canact/canact/issues/335)) ([088ec6c](https://github.com/canact/canact/commit/088ec6cb998e58806b678bc467a3e15adaeb7ac9))

## [0.10.0](https://github.com/canact/canact/compare/v0.9.0...v0.10.0) (2026-10-06)


### Features

* add cache path and cache list ([#296](https://github.com/canact/canact/issues/296)) ([32cb65b](https://github.com/canact/canact/commit/32cb65b65e80f5fa7a5185e8983ba304f16a9bf1))
* add export --all ([#298](https://github.com/canact/canact/issues/298)) ([11620aa](https://github.com/canact/canact/commit/11620aad9840f87c02d37e4a16fdaa362e56fa90)), closes [#289](https://github.com/canact/canact/issues/289)
* add probe --dry-run ([#299](https://github.com/canact/canact/issues/299)) ([1a50f77](https://github.com/canact/canact/commit/1a50f7758356c80e3abb394976787d3750f0fa1e)), closes [#290](https://github.com/canact/canact/issues/290)
* add probe --no-login ([#297](https://github.com/canact/canact/issues/297)) ([fe8de12](https://github.com/canact/canact/commit/fe8de121e2c7630ef5894c20ece11bb0189ef552)), closes [#288](https://github.com/canact/canact/issues/288)
* consume wiremux 0.10.0 ([#318](https://github.com/canact/canact/issues/318)) ([dbdcceb](https://github.com/canact/canact/commit/dbdcceb4bd17e57188c0a0c766e003b587aa8ec3))
* consume wiremux 0.9.3 ([#304](https://github.com/canact/canact/issues/304)) ([f583abf](https://github.com/canact/canact/commit/f583abf8477f6ac10f74e2fbe471294b8af0bdd2))
* exit 2 from canact probe --fail-on ([#321](https://github.com/canact/canact/issues/321)) ([d01dd20](https://github.com/canact/canact/commit/d01dd204396ab61adac23dc245c0af41ed2af899))
* let a host pass its own tool list into the tool probes ([#301](https://github.com/canact/canact/issues/301)) ([91fb739](https://github.com/canact/canact/commit/91fb73964725802a78151054c4cb8b43c56a1155))


### Bug Fixes

* confine MCP probe_model tool arguments ([#293](https://github.com/canact/canact/issues/293)) ([353ddcd](https://github.com/canact/canact/commit/353ddcdf4d8e7b05d02052ce7ceb25828967a324))
* consume wiremux 0.10.3 ([#332](https://github.com/canact/canact/issues/332)) ([c197b36](https://github.com/canact/canact/commit/c197b36d9210294e9c5058c23f333a6a8b46bdc2))
* drop the repeated advertised-context error prefix ([#309](https://github.com/canact/canact/issues/309)) ([502f0e8](https://github.com/canact/canact/commit/502f0e8faf1f6da556c19c29ab410155a22d15cc))
* ignore a blank API key and reject a tools directory ([#312](https://github.com/canact/canact/issues/312)) ([a4f5c1f](https://github.com/canact/canact/commit/a4f5c1f8cbe8841cc3ad933d5c7067dde7d43261))
* include retry-after and the vendor text on a 429 ([#324](https://github.com/canact/canact/issues/324)) ([6fd2c2f](https://github.com/canact/canact/commit/6fd2c2f69dc1e042318fb14007ebe39ad9bcad3b))
* keep probe logs off the key route ([966b331](https://github.com/canact/canact/commit/966b3314d11f5b6b46777d7728134e9d503d752a))
* keep probe logs off the key route ([#331](https://github.com/canact/canact/issues/331)) ([966b331](https://github.com/canact/canact/commit/966b3314d11f5b6b46777d7728134e9d503d752a))
* label inferred XML tool calling as Strong ([#305](https://github.com/canact/canact/issues/305)) ([35e47ee](https://github.com/canact/canact/commit/35e47ee8d589ab97a6a26db512eeaa4a0b8670af))
* omit unprobed vision from the Cline overlay ([#306](https://github.com/canact/canact/issues/306)) ([dc41585](https://github.com/canact/canact/commit/dc415850a6a757356262972107cd24a98efd4e0a))
* refuse a loopback provider whose suffix changes the host ([#326](https://github.com/canact/canact/issues/326)) ([7f0c74c](https://github.com/canact/canact/commit/7f0c74c9555e8938e67f993fdb354cdd4e90269c))
* refuse a shipped-profile host that --base-url does not match ([#322](https://github.com/canact/canact/issues/322)) ([6c6ca3d](https://github.com/canact/canact/commit/6c6ca3df8eaa71f5da2843c154993824996997da))
* reject a base URL port that is not a TCP port ([#311](https://github.com/canact/canact/issues/311)) ([d8b1fcf](https://github.com/canact/canact/commit/d8b1fcfa8e06bd585c7a5537cc6fc134cdc52c13))
* reject a base URL that is not http(s) ([#310](https://github.com/canact/canact/issues/310)) ([2156fb9](https://github.com/canact/canact/commit/2156fb94dfd8e1e4e1a4a3434a8b4fbd7e5dc14f))
* reject a loopback provider that is not a real URL ([#320](https://github.com/canact/canact/issues/320)) ([fabf5ed](https://github.com/canact/canact/commit/fabf5ed90cd4393690141542d4aabec042200a30))
* reject a model id that contains a control character ([#323](https://github.com/canact/canact/issues/323)) ([67fbf60](https://github.com/canact/canact/commit/67fbf6083336a91d279c7fc1398893f4f2e41aa7))
* report tools-file JSON errors accurately ([#307](https://github.com/canact/canact/issues/307)) ([8f6b510](https://github.com/canact/canact/commit/8f6b510c8bbc41a1bb53d13e5de281bdf10315e0))
* say a tools-file item must be an object ([#308](https://github.com/canact/canact/issues/308)) ([09aff39](https://github.com/canact/canact/commit/09aff39905b21d60db26073e8cd2fb6f6c58c573))
* say an MCP tools value must be an array of objects ([#313](https://github.com/canact/canact/issues/313)) ([1361c30](https://github.com/canact/canact/commit/1361c30eec7c581468562257ce614009dcdf42d1))
* say when a probe cache parent is a file ([#316](https://github.com/canact/canact/issues/316)) ([97486d0](https://github.com/canact/canact/commit/97486d02f4ef30f4bb4730da335a39f40e0c6072))
* say when a tools file parent is a file ([#317](https://github.com/canact/canact/issues/317)) ([d9fb44c](https://github.com/canact/canact/commit/d9fb44ce762eb9a6a84ef25b7a412c48817bf1b6))
* say when an export directory parent is a file ([#315](https://github.com/canact/canact/issues/315)) ([5b57d21](https://github.com/canact/canact/commit/5b57d21d737d05708ebddea208664997945b4ade))
* say when export model or provider is empty ([#314](https://github.com/canact/canact/issues/314)) ([f932699](https://github.com/canact/canact/commit/f9326991b5a833aa7e3d4a3928012a521433c05c))
* state the human-table count and tool-selection status ([#295](https://github.com/canact/canact/issues/295)) ([9c971ae](https://github.com/canact/canact/commit/9c971ae229aa8ad762244294e90fffa9eabed3e0)), closes [#285](https://github.com/canact/canact/issues/285) [#286](https://github.com/canact/canact/issues/286)

## [0.9.0](https://github.com/canact/canact/compare/v0.8.0...v0.9.0) (2026-09-27)


### Features

* consume wiremux 0.9.1 ([#277](https://github.com/canact/canact/issues/277)) ([ac09d10](https://github.com/canact/canact/commit/ac09d10371c50e3e62eecfb6a84e2531f8eaa2ca))
* consume wiremux 0.9.2 ([#281](https://github.com/canact/canact/issues/281)) ([bdc6534](https://github.com/canact/canact/commit/bdc6534dbb16a30661ef390b00b0c6f862369456))


### Bug Fixes

* name only the env vars an MCP provider will use ([#283](https://github.com/canact/canact/issues/283)) ([8480ef7](https://github.com/canact/canact/commit/8480ef7981094e08c738cfe92304b34482d90ef7))
* type connect failures as ProbeError::Unreachable ([#282](https://github.com/canact/canact/issues/282)) ([535a993](https://github.com/canact/canact/commit/535a9930852039c04a694d78731d1c8214d426ee))

## [0.8.0](https://github.com/canact/canact/compare/v0.7.0...v0.8.0) (2026-09-21)


### Features

* consume wiremux 0.8.0 ([#273](https://github.com/canact/canact/issues/273)) ([ad59fa4](https://github.com/canact/canact/commit/ad59fa47b804e03b946992aa78cf015dfe10d71e))


### Bug Fixes

* map lmstudio and vllm overlay providers to LiteLLM families ([#266](https://github.com/canact/canact/issues/266)) ([5cff9ea](https://github.com/canact/canact/commit/5cff9ea011fce4d83423f4d4dfe129894b2b7d9f))
* map oauth refresh failure to Auth ([#272](https://github.com/canact/canact/issues/272)) ([cb55345](https://github.com/canact/canact/commit/cb553450386587bf76094029ede6b9a05c818bcb))
* refresh Claude oat and matrix plumbing leftovers ([#271](https://github.com/canact/canact/issues/271)) ([994b14b](https://github.com/canact/canact/commit/994b14be721581d0675bcbb85bd7bb3e7593eb85))
* refuse invalid MCP cheap/suite flags and empty cache ([#264](https://github.com/canact/canact/issues/264)) ([1d4b4e9](https://github.com/canact/canact/commit/1d4b4e929e5c95bee83d8da4a9629ad8dbd77cfb))
* treat openai-codex and codex as one cache family ([#274](https://github.com/canact/canact/issues/274)) ([bb0e096](https://github.com/canact/canact/commit/bb0e096ab046d4ca3ce55be944d2ca7ff738c5b7))
* treat whitespace-only base_url as omitted for oauth skip ([#267](https://github.com/canact/canact/issues/267)) ([e123169](https://github.com/canact/canact/commit/e123169847caf69e131bc2dfa89961e765e6060c))
* trim CLI suite, advertised-context, and path flags ([#265](https://github.com/canact/canact/issues/265)) ([321dd86](https://github.com/canact/canact/commit/321dd86f506a49988994c2a698a487e2f851ee80))
* trim MCP api_key_env and refuse invalid advertised_context ([#262](https://github.com/canact/canact/issues/262)) ([b1ae10b](https://github.com/canact/canact/commit/b1ae10b066143bfc63474edf9cf5d8b5c39220a7))

## [0.7.0](https://github.com/canact/canact/compare/v0.6.0...v0.7.0) (2026-09-18)


### Features

* consume wiremux 0.7.0 ([#258](https://github.com/canact/canact/issues/258)) ([f1b44d4](https://github.com/canact/canact/commit/f1b44d4357835307b7e8688e3df89efb7fbb5191))
* route groq and bedrock and classify Ollama Display ([#239](https://github.com/canact/canact/issues/239)) ([4a5fd55](https://github.com/canact/canact/commit/4a5fd553ba102de092ef44721d254bb76983ea0b))


### Bug Fixes

* abort when vendor chat says model not found ([#245](https://github.com/canact/canact/issues/245)) ([9423da2](https://github.com/canact/canact/commit/9423da2670084eb8b4d6b9c95f5ca949d4c1f49c))
* append /v1 to Ollama listen URLs ([#255](https://github.com/canact/canact/issues/255)) ([b6d0dba](https://github.com/canact/canact/commit/b6d0dbaa2b43198706e32d471de72351f21dfb42))
* collapse whitespace-equivalent model ids in cache lookup ([#256](https://github.com/canact/canact/issues/256)) ([f6ca459](https://github.com/canact/canact/commit/f6ca459d419b2e4adf648c52ccd70cf140f1f004))
* do not call a directory cache an internal error ([#252](https://github.com/canact/canact/issues/252)) ([6d05729](https://github.com/canact/canact/commit/6d0572950f92dbba36e2cd3369c9b701823251ad))
* flush folded tool calls on ToolCallEnd ([#259](https://github.com/canact/canact/issues/259)) ([a8e4a8c](https://github.com/canact/canact/commit/a8e4a8cc960a82b9f70daa92d811bc323e865bcd))
* honor explicit groq base-url and tighten folded 404 ([#241](https://github.com/canact/canact/issues/241)) ([da31a08](https://github.com/canact/canact/commit/da31a08566793f62d737a20ae374624572d43aff))
* list every GET /models id when --model is missing ([#244](https://github.com/canact/canact/issues/244)) ([12f5c3f](https://github.com/canact/canact/commit/12f5c3f19ef7371c10eca6edad37bb389b824bed))
* map groq and bedrock hosts to overlay families ([#242](https://github.com/canact/canact/issues/242)) ([ebb2a69](https://github.com/canact/canact/commit/ebb2a69a2a805c72add5dcb549de66d262d95550))
* print not probed for skipped human-table rows ([#246](https://github.com/canact/canact/issues/246)) ([516d4c3](https://github.com/canact/canact/commit/516d4c35489faf102179078acf31ac1df1d10b5e))
* refuse --cheap when --suite is not policy ([#248](https://github.com/canact/canact/issues/248)) ([660b8c2](https://github.com/canact/canact/commit/660b8c295ca83ac018c15a2f4a8271bcecdbfe3b))
* refuse a directory as the probe cache path ([#251](https://github.com/canact/canact/issues/251)) ([ba8408f](https://github.com/canact/canact/commit/ba8408f6f9829e07e7678cf1aa7323c8b81cd06d))
* refuse advertised-context 0 ([#250](https://github.com/canact/canact/issues/250)) ([2f8afe6](https://github.com/canact/canact/commit/2f8afe6980a286b4ffb1bf83ba9000c9cdab82ad))
* replace alias Aider overlay names on re-export ([#243](https://github.com/canact/canact/issues/243)) ([bdc4817](https://github.com/canact/canact/commit/bdc481797dfd5dce2d6f2e0462b9718a6be8074c))
* treat an empty probe cache file as empty ([#247](https://github.com/canact/canact/issues/247)) ([1986ace](https://github.com/canact/canact/commit/1986acef8c2c33142d08f8ab96cb9942bf6f99c7))
* treat multimodal refusal as measured Weak vision ([#249](https://github.com/canact/canact/issues/249)) ([68eb017](https://github.com/canact/canact/commit/68eb017f50f7b3aa47000844bd24089dc4f4c370))
* trim whitespace on --model before cache lookup ([#253](https://github.com/canact/canact/issues/253)) ([58189ed](https://github.com/canact/canact/commit/58189ed3c951329d088bcec100914ec6144ce922))
* trim whitespace on --provider before routing ([#254](https://github.com/canact/canact/issues/254)) ([8620272](https://github.com/canact/canact/commit/8620272ba2b17ca1f8afb60d5b684d62f77ddf81))
* trim whitespace on explicit --base-url before host routing ([#257](https://github.com/canact/canact/issues/257)) ([e029bbf](https://github.com/canact/canact/commit/e029bbf954b52876ed4d7d0b7a02c74014235760))

## [0.6.0](https://github.com/canact/canact/compare/v0.5.0...v0.6.0) (2026-09-16)


### Features

* consume wiremux 0.3.0 ([#226](https://github.com/canact/canact/issues/226)) ([0b2ee16](https://github.com/canact/canact/commit/0b2ee16ff8befee3cd42087ded38bd5650870f85))
* consume wiremux 0.4.0 ([#228](https://github.com/canact/canact/issues/228)) ([79ce145](https://github.com/canact/canact/commit/79ce145d73f8c1f88cbfe0c80710ac18e3200d03))
* consume wiremux 0.5.0 ([#230](https://github.com/canact/canact/issues/230)) ([faf2c76](https://github.com/canact/canact/commit/faf2c761de90da44042660934c395dc364ff3997))
* consume wiremux 0.6.0 ([#233](https://github.com/canact/canact/issues/233)) ([85bab8a](https://github.com/canact/canact/commit/85bab8a6601cf94a71bc6a6eec4f1121ee75c208))
* use Grok login when XAI_API_KEY is unset ([#227](https://github.com/canact/canact/issues/227)) ([e401cbd](https://github.com/canact/canact/commit/e401cbdba2a7dd890088d379188777c2ba854c5b))


### Bug Fixes

* print advertised window and unprobed vision in human table ([#225](https://github.com/canact/canact/issues/225)) ([f568108](https://github.com/canact/canact/commit/f568108f51b041b035894f96fb7d470d612814e2))
* read Grok Build context_window in catalog helper ([#231](https://github.com/canact/canact/issues/231)) ([038e151](https://github.com/canact/canact/commit/038e1517a1143f0d9e30e929ad82194d3958883e))
* read USER Claude keychain and ignore catalog vision false ([#224](https://github.com/canact/canact/issues/224)) ([adb30f2](https://github.com/canact/canact/commit/adb30f2a86d8a5dd27c584fcafa97e3ada52a409))
* recover advertised window and name missing cloud keys ([#222](https://github.com/canact/canact/issues/222)) ([dd0f44c](https://github.com/canact/canact/commit/dd0f44c630e3e1e2694787ae7b91650bff748e72))
* route streamed tool-call arg deltas by index ([#235](https://github.com/canact/canact/issues/235)) ([09243b2](https://github.com/canact/canact/commit/09243b227fc06e523ee9266d7b7390f6eded5b82))
* route wiremux tool-call arg deltas by index ([#234](https://github.com/canact/canact/issues/234)) ([e8a14aa](https://github.com/canact/canact/commit/e8a14aa3f5ea53a6acf0a6dbad1528fd5fb0df19))
* treat MCP GROK_API_KEY as the xAI family ([#229](https://github.com/canact/canact/issues/229)) ([afab08b](https://github.com/canact/canact/commit/afab08b359215118560fedd8d0a74eb780927c67))

## [0.5.0](https://github.com/canact/canact/compare/v0.4.0...v0.5.0) (2026-09-14)


### Features

* add typed NotFound and ProbeResponse host constructors ([#221](https://github.com/canact/canact/issues/221)) ([41cb978](https://github.com/canact/canact/commit/41cb9786b74c54cbb37a5c06aa9135e9681767c2)), closes [#219](https://github.com/canact/canact/issues/219) [#220](https://github.com/canact/canact/issues/220)
* export NotFound classifier and think-strip helpers ([#216](https://github.com/canact/canact/issues/216)) ([9c270c4](https://github.com/canact/canact/commit/9c270c4b51ea0fe288bde9796bc12bea4e4fb4dd))

## [0.4.0](https://github.com/canact/canact/compare/v0.3.0...v0.4.0) (2026-09-14)


### Features

* consume wiremux 0.2.1 for LLM connect ([#211](https://github.com/canact/canact/issues/211)) ([63fc98a](https://github.com/canact/canact/commit/63fc98abb8f4eb8615a21ab3308a02e3a2bdbba9))


### Bug Fixes

* abort unknown-model 400 and log refresh merge errors ([#208](https://github.com/canact/canact/issues/208)) ([93564d5](https://github.com/canact/canact/commit/93564d5d33134bbf90de3b3653dfdfc10d1c31c8))
* do not send OPENAI_API_KEY to xAI or Anthropic hosts ([#213](https://github.com/canact/canact/issues/213)) ([1fd7c93](https://github.com/canact/canact/commit/1fd7c9327ed8f59b0b5c80b0a0547b399e7b06a2))
* keep send-timeouts session-local and restore think-tag strip ([#212](https://github.com/canact/canact/issues/212)) ([65ce753](https://github.com/canact/canact/commit/65ce753fe7f7f55ceb1fbafe62c7291f9f871762))

## [0.3.0](https://github.com/canact/canact/compare/v0.2.0...v0.3.0) (2026-09-09)


### Features

* public CapabilityProfile constructor and 0.2 matrix cells ([#204](https://github.com/canact/canact/issues/204)) ([aef5c9c](https://github.com/canact/canact/commit/aef5c9c90623b2ef417780655d40ea1c77794810))


### Bug Fixes

* keep 0.2 host-policy fields honest ([#206](https://github.com/canact/canact/issues/206)) ([3628e46](https://github.com/canact/canact/commit/3628e46b4b2e12df43e726f55e6ca4dc99b2c289))

## [0.2.0](https://github.com/canact/canact/compare/v0.1.2...v0.2.0) (2026-09-08)


### Features

* add canact matrix plumbing table ([#199](https://github.com/canact/canact/issues/199)) ([22fcaee](https://github.com/canact/canact/commit/22fcaee3545ad485dcf71c21f24318934ca685ee)), closes [#183](https://github.com/canact/canact/issues/183)
* add constraintPlacement from system-message probe ([#198](https://github.com/canact/canact/issues/198)) ([b85f442](https://github.com/canact/canact/commit/b85f442557de4a1561eabd9c049031f51c5050cd)), closes [#179](https://github.com/canact/canact/issues/179)
* constrain the vision reply to two letters or NONE ([#196](https://github.com/canact/canact/issues/196)) ([e26a748](https://github.com/canact/canact/commit/e26a7485a67115e0958613a32df1964142f1d597)), closes [#181](https://github.com/canact/canact/issues/181)
* derive context_faithfulness from ladder recall ([#194](https://github.com/canact/canact/issues/194)) ([5a7405b](https://github.com/canact/canact/commit/5a7405be09740bb796c82583a6789124b966f3a5)), closes [#178](https://github.com/canact/canact/issues/178)
* drop echoable unified-diff format card ([#197](https://github.com/canact/canact/issues/197)) ([36b67c4](https://github.com/canact/canact/commit/36b67c48a0b64a5c9290d20c44ad623b1a2e1944)), closes [#181](https://github.com/canact/canact/issues/181)
* measure maxOutputTokens from provider rejects ([#193](https://github.com/canact/canact/issues/193)) ([9a2f3a4](https://github.com/canact/canact/commit/9a2f3a4e130eb01164d5f31759605e7a3c5cd73e))
* promote plumbing dimensions into host-policy fields ([#191](https://github.com/canact/canact/issues/191)) ([2ea1144](https://github.com/canact/canact/commit/2ea1144e85b270ac8ca57edc4b20f8f1f9744edc)), closes [#175](https://github.com/canact/canact/issues/175)
* suite tiers and per-dimension cache keys ([#192](https://github.com/canact/canact/issues/192)) ([f608d76](https://github.com/canact/canact/commit/f608d76523d33f43f7186c25a5dea9a8f345ced6))


### Bug Fixes

* collapse matrix rows on provider-prefixed model ids ([#200](https://github.com/canact/canact/issues/200)) ([da20065](https://github.com/canact/canact/commit/da20065b3fa730e0e659cf110428d009944c7f4a))
* reuse catalog-filled cache rows on the probe fast path ([#189](https://github.com/canact/canact/issues/189)) ([7cedff6](https://github.com/canact/canact/commit/7cedff60d474f831448760f8f8181ae324795a28)), closes [#173](https://github.com/canact/canact/issues/173)
* stop writing the ladder floor into overlay windows ([#186](https://github.com/canact/canact/issues/186)) ([f3063d6](https://github.com/canact/canact/commit/f3063d635c519721981e660dad0655f6f7cb4eea)), closes [#171](https://github.com/canact/canact/issues/171)

## [0.1.2](https://github.com/canact/canact/compare/v0.1.1...v0.1.2) (2026-09-08)


### Bug Fixes

* redact xai- keys in HTTP error bodies ([#156](https://github.com/canact/canact/issues/156)) ([6591a28](https://github.com/canact/canact/commit/6591a280d739163cd8ca0957a954a454d7df3d72))
* refuse MCP catalog without a key; Claude refresh on connect fail ([#158](https://github.com/canact/canact/issues/158)) ([8e2af68](https://github.com/canact/canact/commit/8e2af6811ed616ba49bf890762598c466aa14ebe))
* route MCP keys by provider ([#155](https://github.com/canact/canact/issues/155)) ([1ad1780](https://github.com/canact/canact/commit/1ad1780b5ba556b588e96b2cc0eed5a69dd03307))
* Scoop checkver regex should match digits ([#152](https://github.com/canact/canact/issues/152)) ([3727eba](https://github.com/canact/canact/commit/3727eba5813d4c53f4dbd5adf07f3313c72f975e))

## [0.1.1] - 2026-09-07

- cargo-dist GitHub Release archives for macOS, Linux, and Windows x64.
- Shell and PowerShell installers from the GitHub Release.
- Homebrew formula push to `canact/homebrew-tap` after those archives exist.
- Scoop bucket rewrite in `canact/scoop-bucket` (Windows x64 zip).
- crates.io and docs.rs README badges.
- `llms.txt` install line: `cargo install canact --locked --features cli`.
- OpenSSF Best Practices listing and README badge.
- FOSSA license scan workflow and filter script.
- cargo-fuzz targets plus a CI smoke job.

## [0.1.0] - 2026-09-07

First crates.io release.

- Launch README, `llms.txt`, GitHub About, and crate keywords.
- `canact` with no subcommand prints help instead of `Not ready.`
- Dry `examples/` for host-policy JSON and Aider/Cline overlay files.
- Community files, DCO, and stealth-safe CI (CodeQL, Dependency Review,
  Scorecard, lychee, semantic PR titles, actionlint, zizmor, cargo-deny).
- Org avatar and repository social preview (source: `docs/brand/canact.svg`).
