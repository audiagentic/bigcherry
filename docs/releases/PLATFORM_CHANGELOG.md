# Changelog

## [2.115.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.114.0...bc-platform-2.115.0) (2027-01-02)


### New and changed

* **ci:** open one checklist issue per new Radiance tag ([#3748](https://github.com/audiagentic/bigcherry/issues/3748)) ([3dfccb8](https://github.com/audiagentic/bigcherry/commit/3dfccb82a17922041010d85a1ee73b13b34d6daa))
* **ci:** report Radiance pin triage on each new bump issue ([#3938](https://github.com/audiagentic/bigcherry/issues/3938)) ([b1de252](https://github.com/audiagentic/bigcherry/commit/b1de252ec1772430fa8d951f034972bc74876754))
* **lab:** compare Radiance releases against recorded measurements (RUM80) ([#4056](https://github.com/audiagentic/bigcherry/issues/4056)) ([044d4a8](https://github.com/audiagentic/bigcherry/commit/044d4a8fe027920f003a2ae7931627e547407e52))
* **layouts:** faster drafting in the production Flash-Next and Glimmer layouts ([#4033](https://github.com/audiagentic/bigcherry/issues/4033)) ([1a4f813](https://github.com/audiagentic/bigcherry/commit/1a4f813598332e7740dea40d74f018b4d991a263))
* **layouts:** Flash-Next's cache takes what its experts leave ([#4091](https://github.com/audiagentic/bigcherry/issues/4091)) ([45e4abc](https://github.com/audiagentic/bigcherry/commit/45e4abc3de3ba4860413eb617a78e08715c73f98))
* **layouts:** learned expert placement as a Flash-Next test layout (RUM57) ([#4036](https://github.com/audiagentic/bigcherry/issues/4036)) ([bee4ca2](https://github.com/audiagentic/bigcherry/commit/bee4ca2494e1f328c5a3705cd945134b5edf5fa2))
* **layouts:** learned expert placement in the production Flash-Next layout ([#4037](https://github.com/audiagentic/bigcherry/issues/4037)) ([5fcfa46](https://github.com/audiagentic/bigcherry/commit/5fcfa465dca85074633571bba3bb37b4ebf48bb0))
* **layouts:** run the Flash-Next helpers inside the engine (ENG29) ([#4219](https://github.com/audiagentic/bigcherry/issues/4219)) ([fa8f146](https://github.com/audiagentic/bigcherry/commit/fa8f146e3230b94204f11090a0e3a1b96c6c5e89))
* **layouts:** select three-card Glimmer with 16/8 cache ([#3914](https://github.com/audiagentic/bigcherry/issues/3914)) ([019a50c](https://github.com/audiagentic/bigcherry/commit/019a50c6a24e2348f3206d94db93e36e8779b64f))
* **layouts:** two helper hand-off lanes for Flash-Next ([#4024](https://github.com/audiagentic/bigcherry/issues/4024)) ([9ff0678](https://github.com/audiagentic/bigcherry/commit/9ff0678adeaa1156819ba488d0f476204a2c43d1))
* **moe-remote:** run the expert helpers inside the engine (ENG29) ([#4200](https://github.com/audiagentic/bigcherry/issues/4200)) ([db136bc](https://github.com/audiagentic/bigcherry/commit/db136bc64ec45d739f3a40d71640f03a105944da))
* **patch:** promote rad0136_prefill_loan_return ([#3768](https://github.com/audiagentic/bigcherry/issues/3768)) ([247fbe5](https://github.com/audiagentic/bigcherry/commit/247fbe581f5d830c0f475e7e3f64c1ed6941a77e))
* **patch:** promote rad0140_rsc61_xp_idle ([#3839](https://github.com/audiagentic/bigcherry/issues/3839)) ([59152c0](https://github.com/audiagentic/bigcherry/commit/59152c080d09eba478e61f18038af4eba7b53a34))
* **patch:** promote rad0142_draft_window_default ([#3926](https://github.com/audiagentic/bigcherry/issues/3926)) ([2b4d806](https://github.com/audiagentic/bigcherry/commit/2b4d8061205959736f6d77bc818699845dd35ef6))
* **patch:** promote rad0143_rsc61_kv_on_step ([#3860](https://github.com/audiagentic/bigcherry/issues/3860)) ([72d0426](https://github.com/audiagentic/bigcherry/commit/72d04262f0df4809408aac2e8ba5a94dfacc8f95))
* **patch:** promote rad0144_rsc53_experts_first ([#3865](https://github.com/audiagentic/bigcherry/issues/3865)) ([7f949e7](https://github.com/audiagentic/bigcherry/commit/7f949e7424796eeaf4984efdfde80515c351c28b))
* **patch:** promote rad0146_rsc63_table_direct ([#3904](https://github.com/audiagentic/bigcherry/issues/3904)) ([f4810aa](https://github.com/audiagentic/bigcherry/commit/f4810aaa89c66e4c145498a94c62723f9e8c7a8f))
* **patch:** promote rad0150_rum79_exchange_park ([#4083](https://github.com/audiagentic/bigcherry/issues/4083)) ([8e0ae4c](https://github.com/audiagentic/bigcherry/commit/8e0ae4cb4dc3a4fc02ec1ddba6da11627d8b9903))
* **patch:** promote rad0155_expert_split ([#4196](https://github.com/audiagentic/bigcherry/issues/4196)) ([16da863](https://github.com/audiagentic/bigcherry/commit/16da86384a32ca6389129e8559c3873dee7f7938))
* **patch:** serve a shorter length where one session does not fit (RSC55 5c) ([#3942](https://github.com/audiagentic/bigcherry/issues/3942)) ([998758e](https://github.com/audiagentic/bigcherry/commit/998758eb4d3bfced99f451f65705b598e42cbea7))
* **patch:** use what fits for a cache or length that does not (RSC55 5b) ([#3936](https://github.com/audiagentic/bigcherry/issues/3936)) ([77fb1da](https://github.com/audiagentic/bigcherry/commit/77fb1dab6a7e18e20092dede2565e7e1c76de3b0))
* **radiance:** an unstated RAM cache is at least 1.5 times the card cache (RSC59) ([#3800](https://github.com/audiagentic/bigcherry/issues/3800)) ([946c9b4](https://github.com/audiagentic/bigcherry/commit/946c9b420f972a78e8aaf9b482edbccb2102c216))
* **radiance:** bc-serve composes the kernel list from archs.yaml when a config states none (KSR05) ([#3958](https://github.com/audiagentic/bigcherry/issues/3958)) ([75cab01](https://github.com/audiagentic/bigcherry/commit/75cab0100237996b6962c0cb4caa2997fb8804c6))
* **radiance:** bump Radiance 2.12.1 to v2.13.0 (ABI 53) ([#3731](https://github.com/audiagentic/bigcherry/issues/3731)) ([f358431](https://github.com/audiagentic/bigcherry/commit/f358431d910aba199d69028cd294845dca2cbc43))
* **radiance:** copy release binaries to the fork, off unless switched on (RUM70) ([#3794](https://github.com/audiagentic/bigcherry/issues/3794)) ([dec0129](https://github.com/audiagentic/bigcherry/commit/dec0129ddf9d19c81959a7590f3e2bb51a62cccc))
* **radiance:** expand shared NemoChonk cache with 16/8 and resident experts ([#3908](https://github.com/audiagentic/bigcherry/issues/3908)) ([7ef71df](https://github.com/audiagentic/bigcherry/commit/7ef71df80331bff532b69274fb841ec8db64c7e1))
* **radiance:** experts first on unequal ranks, and kv-cache-priority (NCK27 part A) ([#3915](https://github.com/audiagentic/bigcherry/issues/3915)) ([c44e88b](https://github.com/audiagentic/bigcherry/commit/c44e88b20311e681e9b1ba6cd5c74f5f4ac1dea8))
* **radiance:** fused norm, rotary and 16/8 cache write at head 128 (GLM15) ([#3870](https://github.com/audiagentic/bigcherry/issues/3870)) ([ec47ec6](https://github.com/audiagentic/bigcherry/commit/ec47ec6b61a54d9ee32d545657714d8c47f80314))
* **radiance:** move routed experts to ranks with spare VRAM ([#3998](https://github.com/audiagentic/bigcherry/issues/3998)) ([318b7a4](https://github.com/audiagentic/bigcherry/commit/318b7a44c57987bd0048df79fc922f09f15ca5af))
* **radiance:** move the engine pin to 2.14.0 (RUM79 part B) ([#4061](https://github.com/audiagentic/bigcherry/issues/4061)) ([8289496](https://github.com/audiagentic/bigcherry/commit/828949657c6cbb00e80a836a8b250aa1bd3822ca))
* **radiance:** native XTX packed attention for two-card Glimmer (GLM15 B) ([#3862](https://github.com/audiagentic/bigcherry/issues/3862)) ([7b5d747](https://github.com/audiagentic/bigcherry/commit/7b5d747f3c8fd79c275392c3f03408d704de15b5))
* **radiance:** packed 16/8 cache rows for Qwen4 on two XTX ship in libr3d-bc (RSC46) ([#3821](https://github.com/audiagentic/bigcherry/issues/3821)) ([a37e21b](https://github.com/audiagentic/bigcherry/commit/a37e21b64dc80ca140136fa1d1d7ef5b6d7d96ba))
* **radiance:** packed Glimmer test layout for XTX, XTX and R9700 (GLM15 C) ([#3886](https://github.com/audiagentic/bigcherry/issues/3886)) ([dca238f](https://github.com/audiagentic/bigcherry/commit/dca238ffceab19307b76a394c8ae7b4ef6d6faee))
* **radiance:** qualify a reviewed pin and resume publication with bump-run (RUM84) ([#4106](https://github.com/audiagentic/bigcherry/issues/4106)) ([afabe75](https://github.com/audiagentic/bigcherry/commit/afabe75ffd28b34dea5b2140d2a13d3905e7d706))
* **radiance:** releases carry no layouts; bc-serve reads them from the host's folder (RSC52) ([#3913](https://github.com/audiagentic/bigcherry/issues/3913)) ([b4e6d74](https://github.com/audiagentic/bigcherry/commit/b4e6d74964ad78acb36ea19f9c6b3578786edb96))
* **radiance:** replay KV cache traces offline ([#4120](https://github.com/audiagentic/bigcherry/issues/4120)) ([3efe669](https://github.com/audiagentic/bigcherry/commit/3efe669e303a659fa0fbdc8d68dd08533b8dbd46))
* **radiance:** report actual rank memory and classify expert spill ([#3737](https://github.com/audiagentic/bigcherry/issues/3737)) ([4f65e26](https://github.com/audiagentic/bigcherry/commit/4f65e265385560a4954e68b98d018b10306e8151))
* **radiance:** retain up to 144 conversation snapshots on the 27B (RSC44) ([b7294ef](https://github.com/audiagentic/bigcherry/commit/b7294ef878b7dbbf9e1d685093ee90719167e3f6))
* **radiance:** run Glimmer's R9700 windowed decode on the matrix cores with 16/8 (RUM71) ([#3980](https://github.com/audiagentic/bigcherry/issues/3980)) ([d23de94](https://github.com/audiagentic/bigcherry/commit/d23de94275e0ecbc6aa27d0c893286f62f3f08d7))
* **radiance:** run production Qwen4 on three cards as qwen4-tp3-iq8r (RSC69) ([#4151](https://github.com/audiagentic/bigcherry/issues/4151)) ([a766f0d](https://github.com/audiagentic/bigcherry/commit/a766f0d46108ec9da9ca279c144c2c553e59b192))
* **radiance:** small-lanes auto gives a helper its second lane (RSC56) ([#4028](https://github.com/audiagentic/bigcherry/issues/4028)) ([995e29e](https://github.com/audiagentic/bigcherry/commit/995e29e66568e63e9a427bb8bb5d52584e5a1dfe))
* **radiance:** state the helper's small lanes with x-bigcherry.handoff.small-lanes (RSC56) ([#3842](https://github.com/audiagentic/bigcherry/issues/3842)) ([c6cd16b](https://github.com/audiagentic/bigcherry/commit/c6cd16bb217e89cc7cd3732be170056582dec4cf))
* **radiance:** the helper worker's lane in use queues ahead and releases its slots (RSC56) ([#3832](https://github.com/audiagentic/bigcherry/issues/3832)) ([f6dc835](https://github.com/audiagentic/bigcherry/commit/f6dc835e8d2b419c5ed3477c67dbc0073b096949))
* **radiance:** the start log names each stage's read rate (RSC63 step 3) ([#3940](https://github.com/audiagentic/bigcherry/issues/3940)) ([9b102e0](https://github.com/audiagentic/bigcherry/commit/9b102e0fc02efb26a4910413218cdf733f43305b))
* **radiance:** three-rank exchange pieces below the size threshold, with a lower limit (GLM15) ([#3887](https://github.com/audiagentic/bigcherry/issues/3887)) ([cd392b7](https://github.com/audiagentic/bigcherry/commit/cd392b7cb28126cc3b223dfe64715271b02fba0c))
* **radiance:** use overlap by default and verify RAM restores in Gate E (RSC44) ([#4094](https://github.com/audiagentic/bigcherry/issues/4094)) ([604ca54](https://github.com/audiagentic/bigcherry/commit/604ca540a34961e6d4b958c97cda4fa9f06eb92d))
* **release:** fork default branch follows the newest release; triage issue for new upstream (RUM78) ([#4059](https://github.com/audiagentic/bigcherry/issues/4059)) ([6b5f4bb](https://github.com/audiagentic/bigcherry/commit/6b5f4bb2e1fdd9605018a11cb1632cd457dbc25e))
* **release:** publish the Radiance fork from CI, mark it as BigCherry's build, build all GPU targets (RUM70) ([#3962](https://github.com/audiagentic/bigcherry/issues/3962)) ([60816c9](https://github.com/audiagentic/bigcherry/commit/60816c9949e65bf3fe25b528e19275f3f33d8c83))
* **release:** publish the Radiance fork to the new host, mirrored to GitHub (RUM78) ([#4052](https://github.com/audiagentic/bigcherry/issues/4052)) ([a1a86ce](https://github.com/audiagentic/bigcherry/commit/a1a86ceefd09afae2626fd08f1dd48978859edad))
* **release:** the bc-radiance release PR merges itself, with a release:hold label ([#4064](https://github.com/audiagentic/bigcherry/issues/4064)) ([e767aa9](https://github.com/audiagentic/bigcherry/commit/e767aa95c91823344fddd02f7ee6a096af4cd79c))
* **release:** the forks' version branch follows main after it builds (RUM81) ([#4074](https://github.com/audiagentic/bigcherry/issues/4074)) ([51ec424](https://github.com/audiagentic/bigcherry/commit/51ec424a2beaa4eb37fd5c0b908afd2bc803165f))
* **release:** the public forks show each release's own pages and About text (RUM81) ([#4073](https://github.com/audiagentic/bigcherry/issues/4073)) ([66bdd17](https://github.com/audiagentic/bigcherry/commit/66bdd17b43f7d3c729ec16bd73e548aab7b7bca1))
* **serving:** --dispatch-stamps records a serving engine's dispatch times (ENG23) ([#4029](https://github.com/audiagentic/bigcherry/issues/4029)) ([81488b7](https://github.com/audiagentic/bigcherry/commit/81488b7e505eeb4d24b45b29a9c0cb46b2485a44))
* **serving:** choose the size of the RAM cache overlap (RSC44) ([#3987](https://github.com/audiagentic/bigcherry/issues/3987)) ([dc19e37](https://github.com/audiagentic/bigcherry/commit/dc19e37c3bc3448198dee5fa99c7a04da14623a4))
* **serving:** explain helper, drafter and RAM cache readiness at startup ([#3723](https://github.com/audiagentic/bigcherry/issues/3723)) ([25d559f](https://github.com/audiagentic/bigcherry/commit/25d559f2f224d51cfa4aec2f04df5298b2dce86d))
* **serving:** explain when fused writes prevent requested prefill overlap ([#3728](https://github.com/audiagentic/bigcherry/issues/3728)) ([6809ad6](https://github.com/audiagentic/bigcherry/commit/6809ad60a86f29f8b66958b1dfbd4c1306a25e44))
* **serving:** fewer measuring rounds on a fresh start (RSC51) ([#3804](https://github.com/audiagentic/bigcherry/issues/3804)) ([9010a8f](https://github.com/audiagentic/bigcherry/commit/9010a8f8de97b113069b7d1cee5d40d3909d74ea))
* **serving:** keep each model's conversations over a swap, in RAM or on disk (RSC38) ([#3978](https://github.com/audiagentic/bigcherry/issues/3978)) ([b61197d](https://github.com/audiagentic/bigcherry/commit/b61197d8a525fd89274b39b9854f716eff1aa54c))
* **serving:** keep recent conversations, copy ahead of prompts, and save the RAM cache before a stop (RSC44) ([#3999](https://github.com/audiagentic/bigcherry/issues/3999)) ([68e35d8](https://github.com/audiagentic/bigcherry/commit/68e35d8427103e2da6740fdb32612d22bb23d8ac))
* **serving:** keep what fits of the RAM cache at stop, in one write (RSC44 step 8) ([#4045](https://github.com/audiagentic/bigcherry/issues/4045)) ([6529353](https://github.com/audiagentic/bigcherry/commit/65293535079c0788ca855811fe163fa34e33775e))
* **serving:** no host pool when every rank holds its experts (NCK27) ([#3963](https://github.com/audiagentic/bigcherry/issues/3963)) ([34cb616](https://github.com/audiagentic/bigcherry/commit/34cb61645eb543cb7b74adff8c72a8345263f66c))
* **serving:** report layout measurement and combined helper read rates (RSC71) ([#4122](https://github.com/audiagentic/bigcherry/issues/4122)) ([3920507](https://github.com/audiagentic/bigcherry/commit/3920507e81b2c2720ffa5a78d95dbaa799fe249a))
* **serving:** serve several layouts on one port, switched by the request's model name (RSC38) ([#3960](https://github.com/audiagentic/bigcherry/issues/3960)) ([599c370](https://github.com/audiagentic/bigcherry/commit/599c370b1e92fac450d409fe87ef21d997318ae7))
* **serving:** show changes since the last successful start ([#3724](https://github.com/audiagentic/bigcherry/issues/3724)) ([91f36e3](https://github.com/audiagentic/bigcherry/commit/91f36e3f90e9bfd9272c7a6bf303344fd0b60a6f))
* **serving:** show planned and held expert placement ([#4134](https://github.com/audiagentic/bigcherry/issues/4134)) ([d87117a](https://github.com/audiagentic/bigcherry/commit/d87117a960cf4a87887d255fa97f6b478c49011c))
* **serving:** start again once when free memory shrank (RSC55 5a) ([#3935](https://github.com/audiagentic/bigcherry/issues/3935)) ([2900aac](https://github.com/audiagentic/bigcherry/commit/2900aaca4e93ef1bd41f60ad63587b3b00735226))
* **serving:** turn the RAM cache on for three layouts ([#3771](https://github.com/audiagentic/bigcherry/issues/3771)) ([e1fa557](https://github.com/audiagentic/bigcherry/commit/e1fa55798fcd7385bb5faec8f89dd0467fafd9ed))


### Fixes

* **build:** account for allocated blocks and protect active build references (RUM90) ([#4108](https://github.com/audiagentic/bigcherry/issues/4108)) ([88220f7](https://github.com/audiagentic/bigcherry/commit/88220f73e6800f4b03eecce112588c1471d0ad3b))
* **ci:** fetch Radiance source from the reachable mirror ([#3744](https://github.com/audiagentic/bigcherry/issues/3744)) ([8a1c31d](https://github.com/audiagentic/bigcherry/commit/8a1c31d7fd0e0bd99241679e0b08e5721bf507ed))
* **ci:** fetch the upstream source with its history when the shallow fetch times out ([#3874](https://github.com/audiagentic/bigcherry/issues/3874)) ([433033f](https://github.com/audiagentic/bigcherry/commit/433033fbcb9203afdb9cc0b7cb538e1709270379))
* **ci:** name the SSH user in the command ([#3745](https://github.com/audiagentic/bigcherry/issues/3745)) ([f3d7096](https://github.com/audiagentic/bigcherry/commit/f3d7096e433a4f895aa1254e415904bb7efa8833))
* **ci:** sync the Radiance mirror hourly ([#3746](https://github.com/audiagentic/bigcherry/issues/3746)) ([5df5a89](https://github.com/audiagentic/bigcherry/commit/5df5a89951d6dd3b0896b09b85d338cc63e69831))
* **lab:** read Hy4.1 card roles and expert placement at runtime (ENG39) ([#4188](https://github.com/audiagentic/bigcherry/issues/4188)) ([9a08043](https://github.com/audiagentic/bigcherry/commit/9a080438ee80a0f18a4c21791dfc78493ad5b711))
* **layouts:** require release 2140.7.0 for the three-card Qwen4 layout ([#4158](https://github.com/audiagentic/bigcherry/issues/4158)) ([fe751dd](https://github.com/audiagentic/bigcherry/commit/fe751dd241963ef47625c4515723e07b454bd6bb))
* **platform:** keep run state and Git cleanliness honest (WSL12) ([#4218](https://github.com/audiagentic/bigcherry/issues/4218)) ([d497d1e](https://github.com/audiagentic/bigcherry/commit/d497d1e28976ff0cdaff3eabfb83f7122ffb73e0))
* **radiance:** a helper's code preload skips closed libraries (ENG29) ([#4229](https://github.com/audiagentic/bigcherry/issues/4229)) ([b0144e6](https://github.com/audiagentic/bigcherry/commit/b0144e69b8085cfe78d8e9e5d18b3ac485e686ee))
* **radiance:** a request a helper brought down names the helper (RUM31) ([#4009](https://github.com/audiagentic/bigcherry/issues/4009)) ([bf4316f](https://github.com/audiagentic/bigcherry/commit/bf4316f55c223484bb5ce7a6e64ffa84aec0b470))
* **radiance:** avoid repeated walks of unprotected cache tails ([#3766](https://github.com/audiagentic/bigcherry/issues/3766)) ([d707c64](https://github.com/audiagentic/bigcherry/commit/d707c640d2e87027825ba4e3ed25e442624a5667))
* **radiance:** check every layout before comparing release quality and speed (RUM84) ([#4095](https://github.com/audiagentic/bigcherry/issues/4095)) ([da6cdd6](https://github.com/audiagentic/bigcherry/commit/da6cdd6703840094f8ee489eea563b9928cc4a4e))
* **radiance:** count a helper's pre-queue tables in its memory plan (RSC56) ([#4023](https://github.com/audiagentic/bigcherry/issues/4023)) ([c9224fc](https://github.com/audiagentic/bigcherry/commit/c9224fc7d6cfe68831b18e307202f35becb4fe9d))
* **radiance:** derive helper budgets with the stated lanes again (RSC56) ([#4030](https://github.com/audiagentic/bigcherry/issues/4030)) ([ddab31e](https://github.com/audiagentic/bigcherry/commit/ddab31e057a44301beb840e21a1222a99a2abcbc))
* **radiance:** give Glimmer's windowed attention row its wave slot back (RUM82) ([#4109](https://github.com/audiagentic/bigcherry/issues/4109)) ([8744404](https://github.com/audiagentic/bigcherry/commit/8744404406be54293df3f4797acc4174f6ddf528))
* **radiance:** helper test layouts that need release 2130.6.0 say so (RSC52) ([#3927](https://github.com/audiagentic/bigcherry/issues/3927)) ([4fe2338](https://github.com/audiagentic/bigcherry/commit/4fe233807e0518260cc3ba35ed0f56cf6811609d))
* **radiance:** hold small_rows to max_rows only without a small-lane ladder ([#3880](https://github.com/audiagentic/bigcherry/issues/3880)) ([49c5353](https://github.com/audiagentic/bigcherry/commit/49c5353084ad77281aaf714c8bdc7113cb140ac0))
* **radiance:** link imported cache entries into the prefix tree ([#3719](https://github.com/audiagentic/bigcherry/issues/3719)) ([4d2d33b](https://github.com/audiagentic/bigcherry/commit/4d2d33b130b36f75953773d0eda7a6b48316639d))
* **radiance:** NemoChonk production layout needs release 2130.6.0 (RSC52) ([#3934](https://github.com/audiagentic/bigcherry/issues/3934)) ([de55689](https://github.com/audiagentic/bigcherry/commit/de55689b6491e109ee9a769470129d2639418064))
* **radiance:** one mailbox library per engine card (KSR08 PR 3) ([#3906](https://github.com/audiagentic/bigcherry/issues/3906)) ([8386fb6](https://github.com/audiagentic/bigcherry/commit/8386fb6250437d217417ecfbeee59c8308486092))
* **radiance:** preserve latent INT8 rows and stage the Hy4.1 three-card trial (HY01) ([#4167](https://github.com/audiagentic/bigcherry/issues/4167)) ([497a6c2](https://github.com/audiagentic/bigcherry/commit/497a6c24889a9001aaacfba900178f19ad55f521))
* **radiance:** records-migrate converts the older stored manifests it refused ([#3970](https://github.com/audiagentic/bigcherry/issues/3970)) ([a002759](https://github.com/audiagentic/bigcherry/commit/a002759e6faad040153835b41d278748684884ea))
* **radiance:** reload a stalled lane queue on a helper without MES (RSC57) ([#3767](https://github.com/audiagentic/bigcherry/issues/3767)) ([c093013](https://github.com/audiagentic/bigcherry/commit/c0930135d409174387562dfa6ac489ba76e8b773))
* **radiance:** report forced expert moves in both helper modes (ENG29) ([#4215](https://github.com/audiagentic/bigcherry/issues/4215)) ([c2a1e60](https://github.com/audiagentic/bigcherry/commit/c2a1e602a784c9fab8332ac0f266449c6a134992))
* **radiance:** rescore drafts on unequal vocabulary shards ([#4103](https://github.com/audiagentic/bigcherry/issues/4103)) ([5337fa9](https://github.com/audiagentic/bigcherry/commit/5337fa9d9ee71aba934b735ffb7db07f3c6b3561))
* **radiance:** restore a killed server's power settings at the next start ([#4162](https://github.com/audiagentic/bigcherry/issues/4162)) ([432daaa](https://github.com/audiagentic/bigcherry/commit/432daaa0df2d2dbc7e35f85d070170a21719721a))
* **radiance:** share rank zero's picks before advancing multi-card sequences ([#4011](https://github.com/audiagentic/bigcherry/issues/4011)) ([6f8cea1](https://github.com/audiagentic/bigcherry/commit/6f8cea1101569f8f7d81943ccea283ed2ab80212))
* **radiance:** size the shared cache against each rank’s resident experts (RSC69) ([#4117](https://github.com/audiagentic/bigcherry/issues/4117)) ([4122543](https://github.com/audiagentic/bigcherry/commit/41225433e94b4b8cffbec13f1cf264547d835cbf))
* **radiance:** take a helper's stall looks in order (RSC57) ([#3807](https://github.com/audiagentic/bigcherry/issues/3807)) ([990332e](https://github.com/audiagentic/bigcherry/commit/990332e1c844cc78ebc4055940e0406a3e23fe25))
* **release:** keep the verdict when a triage report is cut (RUM78) ([#4067](https://github.com/audiagentic/bigcherry/issues/4067)) ([b1dc6ee](https://github.com/audiagentic/bigcherry/commit/b1dc6ee3cf503e71e4fdb74540d2030dd8c2c58e))
* **results:** account for cold first-token drift and record the 27B and Glimmer checks ([#4048](https://github.com/audiagentic/bigcherry/issues/4048)) ([5e7bcf0](https://github.com/audiagentic/bigcherry/commit/5e7bcf040836cfe863d3372dac75eab7590ff2f7))
* **results:** warn when parity compares different or unknown build origins ([#4003](https://github.com/audiagentic/bigcherry/issues/4003)) ([167050b](https://github.com/audiagentic/bigcherry/commit/167050bf6276a0e8db2f638afd213bc98c501a35))
* **serving:** fund mover spares for stated-cache helpers ([#4115](https://github.com/audiagentic/bigcherry/issues/4115)) ([6f0725f](https://github.com/audiagentic/bigcherry/commit/6f0725ffa37caf718fa04ab01da44665d7d8db47))
* **serving:** include pipelined prefill in startup history ([#3736](https://github.com/audiagentic/bigcherry/issues/3736)) ([272105e](https://github.com/audiagentic/bigcherry/commit/272105e7422485e0d2644c0ea02817f722dcf1c1))
* **serving:** one memory plan for helpers inside the engine (ENG29) ([#4202](https://github.com/audiagentic/bigcherry/issues/4202)) ([82d6b1c](https://github.com/audiagentic/bigcherry/commit/82d6b1ca69e0577bdf1ad9c028af5687a6e9c6db))
* **serving:** refuse invalid model, lane and config inputs early (RSC74) ([#4216](https://github.com/audiagentic/bigcherry/issues/4216)) ([bbb1bcd](https://github.com/audiagentic/bigcherry/commit/bbb1bcd009784962b9865e561ebdee7e2bae9c54))
* **serving:** release the hook lock before histogram writes and replay plain helper plans ([#4035](https://github.com/audiagentic/bigcherry/issues/4035)) ([c905189](https://github.com/audiagentic/bigcherry/commit/c905189e7b32704af511acea83620e07f848e395))
* **serving:** report and name helpers that run inside the engine (ENG29) ([#4204](https://github.com/audiagentic/bigcherry/issues/4204)) ([5d75b7f](https://github.com/audiagentic/bigcherry/commit/5d75b7f33f689390b8de75f2cd24c41df84e43b5))
* **serving:** reserve experts the engine must keep ([#4104](https://github.com/audiagentic/bigcherry/issues/4104)) ([260ec23](https://github.com/audiagentic/bigcherry/commit/260ec238435eef1a456e3bb9ec1ddda067774438))
* **serving:** save a disk kept cache before the stop, so a large one is not cut off (RSC66) ([#3983](https://github.com/audiagentic/bigcherry/issues/3983)) ([884b698](https://github.com/audiagentic/bigcherry/commit/884b698b199aa8fa8afe18f6fce4726931f0b089))
* **serving:** start a power profile on a card without a voltage offset range ([#4031](https://github.com/audiagentic/bigcherry/issues/4031)) ([de5ea0f](https://github.com/audiagentic/bigcherry/commit/de5ea0f409c39eb4a1fa889b6bd81eb50a770306))
* **serving:** verify and start lock a release root they cannot write (RUM72) ([#4017](https://github.com/audiagentic/bigcherry/issues/4017)) ([2b80d51](https://github.com/audiagentic/bigcherry/commit/2b80d5175df9768fc2756bab104f61d2c732a832))


### Performance

* **radiance:** copy the n-gram table with direct reads (RSC63) ([#3890](https://github.com/audiagentic/bigcherry/issues/3890)) ([cb862df](https://github.com/audiagentic/bigcherry/commit/cb862df12fa3d533b7a92355f4569c807bae63f3))
* **radiance:** enable coded exchange for large Glimmer prompt steps ([#4063](https://github.com/audiagentic/bigcherry/issues/4063)) ([ec5e539](https://github.com/audiagentic/bigcherry/commit/ec5e539f78e8566fa09b935b5253e67194ef62ed))
* **radiance:** opt-in coded host exchange for three-rank serial reductions (GLM15) ([#3912](https://github.com/audiagentic/bigcherry/issues/3912)) ([6a37db4](https://github.com/audiagentic/bigcherry/commit/6a37db407b3cecbfe01893a60de05730836e9d07))
* **radiance:** pair sorted MXFP4 down projection rows on XTX (NCK26) ([#3879](https://github.com/audiagentic/bigcherry/issues/3879)) ([34dbf6c](https://github.com/audiagentic/bigcherry/commit/34dbf6cdf76641d82f6f17bf909aab1ee1fa7987))
* **radiance:** read the helper's experts ahead with direct reads (RSC63) ([#3891](https://github.com/audiagentic/bigcherry/issues/3891)) ([230c170](https://github.com/audiagentic/bigcherry/commit/230c170328f25bcc136d424f7d9c43ed3f6e2d2d))
* **radiance:** serve Qwen4's E4M3 gated-residual read from libr3d's unit (RSC46) ([#3835](https://github.com/audiagentic/bigcherry/issues/3835)) ([6f59d9f](https://github.com/audiagentic/bigcherry/commit/6f59d9f55d867bc78dbc775c739b1a6def67f98b))
* **radiance:** serve Qwen4's int8 prefill and gated decode from upstream's rows (RSC46) ([#3828](https://github.com/audiagentic/bigcherry/issues/3828)) ([5ff8193](https://github.com/audiagentic/bigcherry/commit/5ff819390a92b38234e8f10e322acc2692d0e992))
* **radiance:** skip empty half tiles in the NemoChonk prompt down projection from 1792 token rows (NCK23) ([#4232](https://github.com/audiagentic/bigcherry/issues/4232)) ([982745a](https://github.com/audiagentic/bigcherry/commit/982745a1fc937996df3225c9cc612666fd0d53e2))
* **radiance:** start the paired down projection at 16 token rows on NemoChonk XTX ranks (NCK23) ([#4230](https://github.com/audiagentic/bigcherry/issues/4230)) ([2652bde](https://github.com/audiagentic/bigcherry/commit/2652bde8251f33f396235998471063ce292c1bc7))
* **radiance:** two exchange pieces for the three-card 27B at four and eight clients (GLM15) ([#3894](https://github.com/audiagentic/bigcherry/issues/3894)) ([ba7fd2e](https://github.com/audiagentic/bigcherry/commit/ba7fd2eb2b6a72471d32b830c638e0b16cc98726))
* **radiance:** use native XTX decode for packed GQA6 attention ([#3961](https://github.com/audiagentic/bigcherry/issues/3961)) ([b6c9df6](https://github.com/audiagentic/bigcherry/commit/b6c9df6c5731c13fef9cb4473e4f1e6c893063d7))
* **radiance:** use native XTX prefill for packed GQA6 attention ([#3965](https://github.com/audiagentic/bigcherry/issues/3965)) ([8170fe6](https://github.com/audiagentic/bigcherry/commit/8170fe66ca603a99bb433b73ad6fe57ed19e2674))

## [2.114.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.113.1...bc-platform-2.114.0) (2026-12-23)


### New and changed

* **radiance:** size the snapshot store with the cache it serves (checkpoint_share resumable) ([#3625](https://github.com/audiagentic/bigcherry/issues/3625)) ([5d064ea](https://github.com/audiagentic/bigcherry/commit/5d064eaecb5af8ad372f0a33205b7f1ba8e3b206))

## [2.113.1](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.113.0...bc-platform-2.113.1) (2026-12-23)


### Performance

* **radiance:** accelerate wide MXFP4 expert prefill on gfx1100 ([#3620](https://github.com/audiagentic/bigcherry/issues/3620)) ([9dca527](https://github.com/audiagentic/bigcherry/commit/9dca527ff1dac856f93659af84ddbba36d104b1d))

## [2.113.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.112.2...bc-platform-2.113.0) (2026-12-23)


### New and changed

* **radiance:** experiment checkpoint-cost-order, evict the snapshot that is cheapest to recompute ([#3610](https://github.com/audiagentic/bigcherry/issues/3610)) ([48be615](https://github.com/audiagentic/bigcherry/commit/48be615c7337bb3a2cc2ab48bb13e2ddb5209bb0))


### Fixes

* **radiance:** fail a composition on a skipped patch edit, and apply the rad0082 copy counter (RCS31) ([#3615](https://github.com/audiagentic/bigcherry/issues/3615)) ([5199022](https://github.com/audiagentic/bigcherry/commit/5199022db891ebe04db91af046bb8158efa27d82))

## [2.112.2](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.112.1...bc-platform-2.112.2) (2026-12-23)


### Fixes

* **radiance:** reserve usable payload for single-rank Nano helper placement ([#3613](https://github.com/audiagentic/bigcherry/issues/3613)) ([b40ee34](https://github.com/audiagentic/bigcherry/commit/b40ee344c9e4819f760362f2fc9adf38a8d7bccc))

## [2.112.1](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.112.0...bc-platform-2.112.1) (2026-12-23)


### Fixes

* **radiance:** admit MXFP4 helpers and fit Nano expert spares across ranks ([#3608](https://github.com/audiagentic/bigcherry/issues/3608)) ([ca1385b](https://github.com/audiagentic/bigcherry/commit/ca1385bf438fcdcdf2baa684d4c06ba0bfa12c1e))

## [2.112.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.111.0...bc-platform-2.112.0) (2026-12-23)


### New and changed

* **radiance:** bump Radiance to 2.12.1 ([#3601](https://github.com/audiagentic/bigcherry/issues/3601)) ([0a468e2](https://github.com/audiagentic/bigcherry/commit/0a468e2644b84a8e9670f58f3d39776ad1bf6f79))

## [2.111.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.110.1...bc-platform-2.111.0) (2026-12-23)


### New and changed

* **radiance:** let one session use the model's maximum context on the shipped configs ([#3563](https://github.com/audiagentic/bigcherry/issues/3563)) ([ef6992e](https://github.com/audiagentic/bigcherry/commit/ef6992e81bcf3ac19d42dc793f78f32d7df2fd43))

## [2.110.1](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.110.0...bc-platform-2.110.1) (2026-12-23)


### Fixes

* **radiance:** limit the derived expert pool to available host memory ([#3581](https://github.com/audiagentic/bigcherry/issues/3581)) ([c2df8da](https://github.com/audiagentic/bigcherry/commit/c2df8da61c3809a462cf278183e3dc92f766206b))

## [2.110.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.109.3...bc-platform-2.110.0) (2026-12-23)


### New and changed

* **radiance:** add packed GQA8 cache support for Qwen4 on the R9700 ([#3583](https://github.com/audiagentic/bigcherry/issues/3583)) ([dce0f20](https://github.com/audiagentic/bigcherry/commit/dce0f2024e05b49c1bfabdb12688c84c21e24202))

## [2.109.3](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.109.2...bc-platform-2.109.3) (2026-12-23)


### Fixes

* **radiance:** the host side of the remote-MoE hand-off is its own library (KSR08) ([#3555](https://github.com/audiagentic/bigcherry/issues/3555)) ([2592cf8](https://github.com/audiagentic/bigcherry/commit/2592cf81d059c087517a3bf6ae510341695be024))

## [2.109.2](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.109.1...bc-platform-2.109.2) (2026-12-23)


### Fixes

* **serving:** let tiered starts measure beyond the initial host pool ([#3559](https://github.com/audiagentic/bigcherry/issues/3559)) ([f4e8449](https://github.com/audiagentic/bigcherry/commit/f4e8449e790f7e382f9b94ad4443ac350738ac7c))

## [2.109.1](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.109.0...bc-platform-2.109.1) (2026-12-23)


### Performance

* **libr3d-bc:** leave bf16 GEMM with up to 8 rows to libr3d's faster kernel ([#3554](https://github.com/audiagentic/bigcherry/issues/3554)) ([5116f82](https://github.com/audiagentic/bigcherry/commit/5116f823ad9d46993ca53eb09ae06de3808e3207))

## [2.109.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.108.1...bc-platform-2.109.0) (2026-12-23)


### New and changed

* **tooling:** collect Radiance kernel needs and audit saved traces ([#3561](https://github.com/audiagentic/bigcherry/issues/3561)) ([97e501f](https://github.com/audiagentic/bigcherry/commit/97e501fe163bb889b97ccab74071bdcf7cd220a2))

## [2.108.1](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.108.0...bc-platform-2.108.1) (2026-12-23)


### Fixes

* **configs:** archive Nano mixed-cache trial and enumerate kernel reach inputs ([#3549](https://github.com/audiagentic/bigcherry/issues/3549)) ([43c7c8b](https://github.com/audiagentic/bigcherry/commit/43c7c8b749677279a027c34df67209111e05b655))

## [2.108.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.107.3...bc-platform-2.108.0) (2026-12-23)


### New and changed

* **radiance:** stop device starts on per-band CPU fallback ([#3545](https://github.com/audiagentic/bigcherry/issues/3545)) ([af03c82](https://github.com/audiagentic/bigcherry/commit/af03c82d2df43378025e448a61292cc22245f157))

## [2.107.3](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.107.2...bc-platform-2.107.3) (2026-12-23)


### Performance

* **radiance:** run gated E4M3 quantisation natively on RX 6900 XT ([#3531](https://github.com/audiagentic/bigcherry/issues/3531)) ([6a34789](https://github.com/audiagentic/bigcherry/commit/6a347891873ae29cd4c6b77a12662a17bb2ad016))

## [2.107.2](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.107.1...bc-platform-2.107.2) (2026-12-23)


### Fixes

* **radiance:** faster, more accurate int8 attention at head 128 on 7900 XTX ([#3523](https://github.com/audiagentic/bigcherry/issues/3523)) ([ffd719b](https://github.com/audiagentic/bigcherry/commit/ffd719bf6212664b5ec47251e56c09b9c4571044))

## [2.107.1](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.107.0...bc-platform-2.107.1) (2026-12-23)


### Fixes

* **radiance:** record the gqa12 unit as not built on gfx11 and check composition in CI ([#3513](https://github.com/audiagentic/bigcherry/issues/3513)) ([1bbff98](https://github.com/audiagentic/bigcherry/commit/1bbff988df5f40cab7c1e572642aeebb42b2e29c))

## [2.107.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.106.0...bc-platform-2.107.0) (2026-12-22)


### New and changed

* **patch:** promote rad0130_context_defaults ([#3509](https://github.com/audiagentic/bigcherry/issues/3509)) ([d1fb677](https://github.com/audiagentic/bigcherry/commit/d1fb677de97067c38fd80ac37ea4b892dc6b42ab))


### Fixes

* **radiance:** a conversation that does not fit the host KV tier keeps its start ([#3508](https://github.com/audiagentic/bigcherry/issues/3508)) ([670a7bb](https://github.com/audiagentic/bigcherry/commit/670a7bb3ca15a66d2eb55af380769970b89f9a15))
* **radiance:** lower the RX 6900 XT helper limits in the efficient power profile example ([#3511](https://github.com/audiagentic/bigcherry/issues/3511)) ([f0e5a9c](https://github.com/audiagentic/bigcherry/commit/f0e5a9cf06592295d58ab4c0787de5d9228f6f1d))
* **radiance:** more accurate 16/8 prefill attention at head 128 ([#3510](https://github.com/audiagentic/bigcherry/issues/3510)) ([c64f7e1](https://github.com/audiagentic/bigcherry/commit/c64f7e188b3aaae1da5a42b16c90041485db09f2))

## [2.106.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.105.4...bc-platform-2.106.0) (2026-12-22)


### New and changed

* **patch:** promote rad0132_tier_empty_leader ([#3502](https://github.com/audiagentic/bigcherry/issues/3502)) ([cb4c250](https://github.com/audiagentic/bigcherry/commit/cb4c2509b499261543cd779b7dd2cc80e5e3bc9e))


### Performance

* **radiance:** run helper input rotation natively on gfx1030 ([#3504](https://github.com/audiagentic/bigcherry/issues/3504)) ([8ca073f](https://github.com/audiagentic/bigcherry/commit/8ca073f82dfb906509cf320a93857d3a801de730))

## [2.105.4](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.105.3...bc-platform-2.105.4) (2026-12-22)


### Fixes

* **radiance:** one packed bf16_i8 KV patch; retire fp8 and bf16_fp8 KV on Flash-Next ([#3477](https://github.com/audiagentic/bigcherry/issues/3477)) ([8bf7b90](https://github.com/audiagentic/bigcherry/commit/8bf7b90e80d001fe7c2b1fe685915a637fe1d3a1))

## [2.105.3](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.105.2...bc-platform-2.105.3) (2026-12-22)


### Fixes

* **radiance:** admit a KV pool below one session again after the refit change ([#3494](https://github.com/audiagentic/bigcherry/issues/3494)) ([3c3a1c4](https://github.com/audiagentic/bigcherry/commit/3c3a1c49b96121a7bac80d4f94adc9965be3ecfe))
* **radiance:** refit the KV pool to a changed expert ranking instead of measuring again ([#3490](https://github.com/audiagentic/bigcherry/issues/3490)) ([36de7b1](https://github.com/audiagentic/bigcherry/commit/36de7b14c4b4072e696946db7a7d8d077e375649))

## [2.105.2](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.105.1...bc-platform-2.105.2) (2026-12-22)


### Fixes

* **bench:** allow scheduler publication before ENG22 snapshots ([#3487](https://github.com/audiagentic/bigcherry/issues/3487)) ([6171c99](https://github.com/audiagentic/bigcherry/commit/6171c9971028fe66f9429554d7693472e186d283))

## [2.105.1](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.105.0...bc-platform-2.105.1) (2026-12-22)


### Performance

* **configs:** Glimmer TP3 uses 8 exchange pieces and verifies drafts in blocks ([#3480](https://github.com/audiagentic/bigcherry/issues/3480)) ([0dcfe0c](https://github.com/audiagentic/bigcherry/commit/0dcfe0c3f9c134d1e33bd85077ef0cf084bdca9e))

## [2.105.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.104.6...bc-platform-2.105.0) (2026-12-22)


### New and changed

* **radiance:** learn expert placement from earlier sessions, off by default ([#3464](https://github.com/audiagentic/bigcherry/issues/3464)) ([5729553](https://github.com/audiagentic/bigcherry/commit/5729553ad5ec224d6cca63cdd6373aa651546f4f))

## [2.104.6](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.104.5...bc-platform-2.104.6) (2026-12-22)


### Fixes

* **radiance:** one card per override kernel library ([#3468](https://github.com/audiagentic/bigcherry/issues/3468)) ([0f82ab7](https://github.com/audiagentic/bigcherry/commit/0f82ab7de19bb78c2c7a1e1feabae8ad5ca75344))
* **radiance:** tier verify checks replicated groups again, and CI runs the memory suite ([#3451](https://github.com/audiagentic/bigcherry/issues/3451)) ([766e5f6](https://github.com/audiagentic/bigcherry/commit/766e5f619cd12b45df70905479a07d1b2f4a36fc))

## [2.104.5](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.104.4...bc-platform-2.104.5) (2026-12-22)


### Performance

* **radiance:** adapt Nano draft depth and keep XTX dot kernels through the router limit ([#3458](https://github.com/audiagentic/bigcherry/issues/3458)) ([77b50a0](https://github.com/audiagentic/bigcherry/commit/77b50a0579030eaaba50257d34a512b72e3591c8))

## [2.104.4](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.104.3...bc-platform-2.104.4) (2026-12-22)


### Fixes

* **radiance:** moe-remote takes the SDK the build names, with no system fallback ([#3453](https://github.com/audiagentic/bigcherry/issues/3453)) ([fbbe6af](https://github.com/audiagentic/bigcherry/commit/fbbe6af9fa3cbfad772d4e3b7f6ad2f1ac535048))
* **tools:** release builds survive a gateway error and a slow runner ([#3452](https://github.com/audiagentic/bigcherry/issues/3452)) ([1a139c0](https://github.com/audiagentic/bigcherry/commit/1a139c08701f5a9e84c3b87aab0f5e52f88b1ae2))

## [2.104.3](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.104.2...bc-platform-2.104.3) (2026-12-22)


### Fixes

* **radiance:** live expert moves are off unless the config turns them on ([#3442](https://github.com/audiagentic/bigcherry/issues/3442)) ([8cf6681](https://github.com/audiagentic/bigcherry/commit/8cf6681f3528276a8f48ccde15ed868e5a80953b))

## [2.104.2](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.104.1...bc-platform-2.104.2) (2026-12-22)


### Fixes

* **bench:** report burst admission and measure Gate E long-prompt overlap ([#3437](https://github.com/audiagentic/bigcherry/issues/3437)) ([0d8b9ea](https://github.com/audiagentic/bigcherry/commit/0d8b9ea2f9f4ec021dd83cddc0b38be53aa82b0e))

## [2.104.1](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.104.0...bc-platform-2.104.1) (2026-12-22)


### Fixes

* **radiance:** account for compiled Nano kernels in gfx11 coverage ([#3436](https://github.com/audiagentic/bigcherry/issues/3436)) ([dcc207e](https://github.com/audiagentic/bigcherry/commit/dcc207e5081944bfb50b84c61367aa357797054a))


### Performance

* **radiance:** keep the 256-group int8 GEMM K-parallel above 48 rows on gfx1100 ([#3432](https://github.com/audiagentic/bigcherry/issues/3432)) ([dece868](https://github.com/audiagentic/bigcherry/commit/dece868bbbc6e383b252209eb3cfe2db9d0ae4df))
* **radiance:** stop the IQ8R int8 GEMM spilling registers above 32 rows on gfx1201 ([#3435](https://github.com/audiagentic/bigcherry/issues/3435)) ([1583fee](https://github.com/audiagentic/bigcherry/commit/1583fee49218969c7f82eeaa482268178134926d))

## [2.104.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.103.0...bc-platform-2.104.0) (2026-12-22)


### New and changed

* **radiance:** context length defaults and configurable session time limits ([#3433](https://github.com/audiagentic/bigcherry/issues/3433)) ([2b4db62](https://github.com/audiagentic/bigcherry/commit/2b4db6249e387acdd3a73c99e2a17f9ba41358b6))
* **radiance:** serve NemoChonk Nano with resident TP3 experts and block MTP ([#3428](https://github.com/audiagentic/bigcherry/issues/3428)) ([6e3652a](https://github.com/audiagentic/bigcherry/commit/6e3652ae6e3d5273d9626b00f9465cfebe4e6861))


### Fixes

* **configs:** restore decode time between Glimmer prefill chunks ([#3429](https://github.com/audiagentic/bigcherry/issues/3429)) ([197d53a](https://github.com/audiagentic/bigcherry/commit/197d53a5132ab844a5f642bbaead4dbd6e3a77bb))
* **tools:** missing patch evidence records warn instead of stopping a build or pin-bump ([#3413](https://github.com/audiagentic/bigcherry/issues/3413)) ([0b9834f](https://github.com/audiagentic/bigcherry/commit/0b9834f5724c5f7f1383f33fd708fb4e9af20e84))

## [2.103.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.102.1...bc-platform-2.103.0) (2026-12-22)


### New and changed

* **radiance:** bump to 2.12.0 and restore Gate E decode performance ([#3414](https://github.com/audiagentic/bigcherry/issues/3414)) ([4187716](https://github.com/audiagentic/bigcherry/commit/4187716eddac4fcd21062537eab5ee9f2a26fb10))

## [2.102.1](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.102.0...bc-platform-2.102.1) (2026-12-22)


### Fixes

* **tools:** refuse a KL report that is malformed or does not match its reference (RAD08) ([#3404](https://github.com/audiagentic/bigcherry/issues/3404)) ([c0b45ba](https://github.com/audiagentic/bigcherry/commit/c0b45ba74dc0e242a746169f827e7dde116fe18c))

## [2.102.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.101.0...bc-platform-2.102.0) (2026-12-22)


### New and changed

* **radiance:** Glimmer TP2 serves 16/8 KV; both Glimmer configs run at stock power ([#3371](https://github.com/audiagentic/bigcherry/issues/3371)) ([f2e967e](https://github.com/audiagentic/bigcherry/commit/f2e967e41a33ea223af5c7233a13e16202317337))

## [2.101.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.100.5...bc-platform-2.101.0) (2026-12-22)


### New and changed

* **patch:** promote rad0128_glm10_pipelined_prefill ([#3359](https://github.com/audiagentic/bigcherry/issues/3359)) ([1b3dae6](https://github.com/audiagentic/bigcherry/commit/1b3dae641415287073c98e822bc9a24f471ea57d))

## [2.100.5](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.100.4...bc-platform-2.100.5) (2026-12-22)


### Fixes

* **build:** map the checkout's engines/ into the ccache slot so component units hit from any worktree ([#3376](https://github.com/audiagentic/bigcherry/issues/3376)) ([42443b3](https://github.com/audiagentic/bigcherry/commit/42443b3e612086c3ef19ab7007331f51beba919f))

## [2.100.4](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.100.3...bc-platform-2.100.4) (2026-12-22)


### Performance

* **radiance:** exact native gfx1100 form for the h128 gqa-8 int8 global prefill ([#3377](https://github.com/audiagentic/bigcherry/issues/3377)) ([b79dfac](https://github.com/audiagentic/bigcherry/commit/b79dfaccd915a9264e4e61ebe8a793ca18d3906c))

## [2.100.3](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.100.2...bc-platform-2.100.3) (2026-12-22)


### Fixes

* **radiance:** key stored plans by the model's container, not its path and mtime ([#3372](https://github.com/audiagentic/bigcherry/issues/3372)) ([09210e4](https://github.com/audiagentic/bigcherry/commit/09210e442ed14c60d47a6b51dfeb1fcb852c2f6c))

## [2.100.2](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.100.1...bc-platform-2.100.2) (2026-12-22)


### Fixes

* **radiance:** rad0117 carries the graph-test pins of its grouped MTP head norm ([#3367](https://github.com/audiagentic/bigcherry/issues/3367)) ([643d0a3](https://github.com/audiagentic/bigcherry/commit/643d0a324dbc95dfe2a10e6ef8a86476ea4b6227))

## [2.100.1](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.100.0...bc-platform-2.100.1) (2026-12-22)


### Fixes

* **bench:** export every KV cache format and refuse malformed values instead of dropping them ([#3365](https://github.com/audiagentic/bigcherry/issues/3365)) ([6056616](https://github.com/audiagentic/bigcherry/commit/605661608f888147c04b355d7fbd99196d72c24c))

## [2.100.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.99.0...bc-platform-2.100.0) (2026-12-21)


### New and changed

* **platform:** review Radiance capabilities and verified tuning receipts offline ([#3354](https://github.com/audiagentic/bigcherry/issues/3354)) ([63e0d0a](https://github.com/audiagentic/bigcherry/commit/63e0d0a924c9cb49b8e7708fb2fede424cb2b4b6))

## [2.99.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.98.3...bc-platform-2.99.0) (2026-12-21)


### New and changed

* **radiance:** build the draft coupling kernels for gfx1100 ([#3347](https://github.com/audiagentic/bigcherry/issues/3347)) ([ef59a35](https://github.com/audiagentic/bigcherry/commit/ef59a3552dd6a29c70eeeed640e1fa0fb68c31a7))


### Fixes

* **radiance:** bootstrap hybrid helpers across dense gaps and trace Nano prefill ([#3348](https://github.com/audiagentic/bigcherry/issues/3348)) ([f836bd3](https://github.com/audiagentic/bigcherry/commit/f836bd309f972fff970086d6a4bce920746a8100))

## [2.98.3](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.98.2...bc-platform-2.98.3) (2026-12-21)


### Performance

* **radiance:** accelerate small Nano expert projections and qualify BF16 capacity ([#3344](https://github.com/audiagentic/bigcherry/issues/3344)) ([8b08010](https://github.com/audiagentic/bigcherry/commit/8b0801077ceb2c129870a8a53e1e0f2774b8bd1f))

## [2.98.2](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.98.1...bc-platform-2.98.2) (2026-12-21)


### Fixes

* **radiance:** cover masked Nano KV reads and reject invalid TP3 expert shares ([#3337](https://github.com/audiagentic/bigcherry/issues/3337)) ([026e651](https://github.com/audiagentic/bigcherry/commit/026e6519d61a5b0499859b395632e70b468ae804))
* **radiance:** probe helper layout at the first routed expert ([#3340](https://github.com/audiagentic/bigcherry/issues/3340)) ([b92036e](https://github.com/audiagentic/bigcherry/commit/b92036e54ff7d9b940646a5eb35ec8e382420d3d))

## [2.98.1](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.98.0...bc-platform-2.98.1) (2026-12-21)


### Performance

* **radiance:** keep Nano experts resident at 1M and verify concurrent decode ([#3334](https://github.com/audiagentic/bigcherry/issues/3334)) ([aa40c6e](https://github.com/audiagentic/bigcherry/commit/aa40c6eb12590d16db784a2d9cb63db3c111e488))

## [2.98.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.97.0...bc-platform-2.98.0) (2026-12-21)


### New and changed

* **radiance:** Muse Glimmer serves a packed 16/8 KV cache at head_dim 128 ([#3327](https://github.com/audiagentic/bigcherry/issues/3327)) ([17d35e3](https://github.com/audiagentic/bigcherry/commit/17d35e3a56de287b02d5fde5ac650eff1968b6f5))


### Performance

* **radiance:** accelerate Nano MXFP4 experts on gfx11 and extend TP3 qualification ([#3330](https://github.com/audiagentic/bigcherry/issues/3330)) ([eff3f22](https://github.com/audiagentic/bigcherry/commit/eff3f2268c7ec674429b44efdbb7f39b21de6ddd))

## [2.97.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.96.0...bc-platform-2.97.0) (2026-12-21)


### New and changed

* **radiance:** stage native Nano MXFP4 experts on the 6900 helper ([#3326](https://github.com/audiagentic/bigcherry/issues/3326)) ([a31cafe](https://github.com/audiagentic/bigcherry/commit/a31cafec198697d69a88871bca5b8a9dec2130bb))

## [2.96.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.95.0...bc-platform-2.96.0) (2026-12-21)


### New and changed

* **radiance:** load Nano TP3 with uneven vocabulary and complete XTX routing ([#3324](https://github.com/audiagentic/bigcherry/issues/3324)) ([4121304](https://github.com/audiagentic/bigcherry/commit/4121304237c0b5a4b4413dc912e72c281b5e87e4))
* **radiance:** stage sparse BF16-key INT8-value cache for Nano ([#3321](https://github.com/audiagentic/bigcherry/issues/3321)) ([e97f85a](https://github.com/audiagentic/bigcherry/commit/e97f85a0d854b95e11ad89f3a586ce0e77893040))

## [2.95.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.94.0...bc-platform-2.95.0) (2026-12-21)


### New and changed

* **radiance:** stage NemoChonk TP3 ownership and paired deployment trials ([#3317](https://github.com/audiagentic/bigcherry/issues/3317)) ([0134e92](https://github.com/audiagentic/bigcherry/commit/0134e92d1afcda5ffe3374ce4ef161bc79e2ea15))

## [2.94.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.93.0...bc-platform-2.94.0) (2026-12-21)


### New and changed

* **radiance:** bring up NemoChonk TP1 and probe packed MXFP4 decode ([#3310](https://github.com/audiagentic/bigcherry/issues/3310)) ([7faf2ca](https://github.com/audiagentic/bigcherry/commit/7faf2caf87e5c60897ff84e1c2670893c7575188))
* **radiance:** Muse Glimmer's window prefill takes the exact native gfx11 form ([#3308](https://github.com/audiagentic/bigcherry/issues/3308)) ([e472b5e](https://github.com/audiagentic/bigcherry/commit/e472b5e483c525dcba68e3ec689e3249f92e1281))

## [2.93.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.92.0...bc-platform-2.93.0) (2026-12-21)


### New and changed

* **patch:** promote rad0120_glm03_kvfirst, rad0121_glm04_museglimmer_owned ([#3298](https://github.com/audiagentic/bigcherry/issues/3298)) ([7f049a6](https://github.com/audiagentic/bigcherry/commit/7f049a63fbaf75b36876bf05cb92196891891406))

## [2.92.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.91.0...bc-platform-2.92.0) (2026-12-21)


### New and changed

* **radiance:** exact native gfx1100 global attention for Muse Glimmer (libr3d-bc) ([#3303](https://github.com/audiagentic/bigcherry/issues/3303)) ([223e9d4](https://github.com/audiagentic/bigcherry/commit/223e9d49fe39ed07de93bc0d2e34cead7f882e13))

## [2.91.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.90.1...bc-platform-2.91.0) (2026-12-21)


### New and changed

* **radiance:** GLM02 Glimmer 1.5 TP2 config for the two XTX ([#3280](https://github.com/audiagentic/bigcherry/issues/3280)) ([aac98d7](https://github.com/audiagentic/bigcherry/commit/aac98d72793468581e1d02fcfe27021ab7333b8a))

## [2.90.1](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.90.0...bc-platform-2.90.1) (2026-12-21)


### Fixes

* **radiance:** Muse Glimmer 1.5 two-call replies no longer leak channel framing into content (rad0122) ([#3284](https://github.com/audiagentic/bigcherry/issues/3284)) ([e47f49a](https://github.com/audiagentic/bigcherry/commit/e47f49abb369c86e5bd96844fc410b0da722c0a9))

## [2.90.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.89.0...bc-platform-2.90.0) (2026-12-21)


### New and changed

* **radiance:** GLM02 h128 gqa16 attention rows in libr3d-bc ([#3278](https://github.com/audiagentic/bigcherry/issues/3278)) ([2e2315b](https://github.com/audiagentic/bigcherry/commit/2e2315bee94277d637ea2b7e5355469707ac5d8b))
* **radiance:** register h128 GQA 8 attention rows in libr3d-bc for Muse Glimmer (GLM05) ([#3270](https://github.com/audiagentic/bigcherry/issues/3270)) ([f8b51fe](https://github.com/audiagentic/bigcherry/commit/f8b51fe6943c571bf20847e28ff1e8e60b0e4ad5))

## [2.89.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.88.2...bc-platform-2.89.0) (2026-12-20)


### New and changed

* **radiance:** bump Radiance 2.9.0 to v2.11.0 (ABI 52) ([#3258](https://github.com/audiagentic/bigcherry/issues/3258)) ([ca0566f](https://github.com/audiagentic/bigcherry/commit/ca0566ffd84fd58c2d22fa30835ec531fc9fb243))

## [2.88.2](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.88.1...bc-platform-2.88.2) (2026-12-20)


### Fixes

* **radiance:** stop passes when VRAM above the baseline is held by no process ([#3261](https://github.com/audiagentic/bigcherry/issues/3261)) ([ebbe25d](https://github.com/audiagentic/bigcherry/commit/ebbe25de9dac80d408a1d4ab8ae340e13ff5acaf))

## [2.88.1](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.88.0...bc-platform-2.88.1) (2026-12-20)


### Fixes

* **pin-bump:** report every failing check in one round and resume after a fix without hand work ([#3255](https://github.com/audiagentic/bigcherry/issues/3255)) ([5da0b67](https://github.com/audiagentic/bigcherry/commit/5da0b67306303636defa94b96a67175324929a9e))

## [2.88.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.87.6...bc-platform-2.88.0) (2026-12-20)


### New and changed

* **configs:** 819,200-token sessions on the long Qwen 27B configuration ([361daff](https://github.com/audiagentic/bigcherry/commit/361daffee89125922c66bf17fcc0a33bbb1190e3))

## [2.87.6](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.87.5...bc-platform-2.87.6) (2026-12-20)


### Fixes

* **radiance:** fit a helper's expert budget to the room its card really has ([#3243](https://github.com/audiagentic/bigcherry/issues/3243)) ([40ec4dd](https://github.com/audiagentic/bigcherry/commit/40ec4ddfcd90c7c1acd42902aa7447c7a6a65e45))

## [2.87.5](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.87.4...bc-platform-2.87.5) (2026-12-19)


### Fixes

* **ci:** keep a timed-out PR build's compiler cache ([#3237](https://github.com/audiagentic/bigcherry/issues/3237)) ([4d3df66](https://github.com/audiagentic/bigcherry/commit/4d3df667627fae1a12b1b4cec021bead26675588))

## [2.87.4](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.87.3...bc-platform-2.87.4) (2026-12-19)


### Fixes

* **build:** read data files from the build output, not the source worktree ([#3210](https://github.com/audiagentic/bigcherry/issues/3210)) ([2851b61](https://github.com/audiagentic/bigcherry/commit/2851b6176405edf44c5123c0991b73f7fa10ee31))

## [2.87.3](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.87.2...bc-platform-2.87.3) (2026-12-19)


### Fixes

* **test:** drop the assertion on the removed helper lane kernels ([#3208](https://github.com/audiagentic/bigcherry/issues/3208)) ([dd88437](https://github.com/audiagentic/bigcherry/commit/dd88437524054bb1c9fa6b80fd557251f0570c0f))

## [2.87.2](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.87.1...bc-platform-2.87.2) (2026-12-19)


### Performance

* **radiance:** W4 many-row GEMM zeroes unrouted rows in its own blocks ([#3145](https://github.com/audiagentic/bigcherry/issues/3145)) ([e0913d2](https://github.com/audiagentic/bigcherry/commit/e0913d28e06f6470cb39f461c6ba2de91f112851))

## [2.87.1](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.87.0...bc-platform-2.87.1) (2026-12-18)


### Fixes

* **moe-remote:** restore replay with serving manifests ([#3179](https://github.com/audiagentic/bigcherry/issues/3179)) ([bf8ef81](https://github.com/audiagentic/bigcherry/commit/bf8ef81aec41e67031f4549a4030551dbda79378))

## [2.87.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.86.0...bc-platform-2.87.0) (2026-12-18)


### New and changed

* **moe-remote:** W4NL64 helper lanes run the engine's expert block and pre-queue ([#3104](https://github.com/audiagentic/bigcherry/issues/3104)) ([94c094e](https://github.com/audiagentic/bigcherry/commit/94c094e5e50894c685da39c5b2393936f2b7a8ef))

## [2.86.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.85.0...bc-platform-2.86.0) (2026-12-18)


### New and changed

* **patch:** promote rad0111_moe_route_report_opt_out ([#3169](https://github.com/audiagentic/bigcherry/issues/3169)) ([99617d0](https://github.com/audiagentic/bigcherry/commit/99617d0d3652b72f9ba8f40a55d3831c8f399363))

## [2.85.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.84.11...bc-platform-2.85.0) (2026-12-18)


### New and changed

* **release:** pin-triage proposes and verifies anchor repairs ([#3163](https://github.com/audiagentic/bigcherry/issues/3163)) ([e8804ea](https://github.com/audiagentic/bigcherry/commit/e8804ea1329924118214852779479e10ae1f359f))


### Performance

* **radiance:** helper native lane skips the routing report flush (rad0111, untested) ([#3160](https://github.com/audiagentic/bigcherry/issues/3160)) ([bae58a9](https://github.com/audiagentic/bigcherry/commit/bae58a9338c02f744f943486f8066534a1f1aef7))

## [2.84.11](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.84.10...bc-platform-2.84.11) (2026-12-17)


### Performance

* **radiance:** W4 row GEMV specialised for K and staging overlapped with expert lookup ([#3156](https://github.com/audiagentic/bigcherry/issues/3156)) ([a4abde5](https://github.com/audiagentic/bigcherry/commit/a4abde57565988b4d32bac15d121154f3b4a208b))

## [2.84.10](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.84.9...bc-platform-2.84.10) (2026-12-17)


### Performance

* **radiance:** W4 row GEMV dispatches routed rows first ([#3151](https://github.com/audiagentic/bigcherry/issues/3151)) ([b7844a8](https://github.com/audiagentic/bigcherry/commit/b7844a84b2e2f0ddad3fd9f43eb7a7bbed4ff25b))

## [2.84.9](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.84.8...bc-platform-2.84.9) (2026-12-17)


### Performance

* **radiance:** fused q/k/v multi GEMM for IQ8R group 256 ([#3144](https://github.com/audiagentic/bigcherry/issues/3144)) ([79c37bc](https://github.com/audiagentic/bigcherry/commit/79c37bc9d10b5898769cee06601cda1a2120b5a5))

## [2.84.8](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.84.7...bc-platform-2.84.8) (2026-12-17)


### Fixes

* **moe-remote:** native prequeue accepts a layer the engine never declared ([#3133](https://github.com/audiagentic/bigcherry/issues/3133)) ([bd4181c](https://github.com/audiagentic/bigcherry/commit/bd4181c27f7bb51e19ecb3af3430c3454fc51606))


### Performance

* **moe-remote:** native large lanes move only routed rows and publish chunks as they write ([#3136](https://github.com/audiagentic/bigcherry/issues/3136)) ([998dbfa](https://github.com/audiagentic/bigcherry/commit/998dbfaa20c4d72ee2711b51197130834041b623))

## [2.84.7](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.84.6...bc-platform-2.84.7) (2026-12-17)


### Fixes

* **moe-remote:** the pre-queued front copies every activation scale ([#3116](https://github.com/audiagentic/bigcherry/issues/3116)) ([2c91431](https://github.com/audiagentic/bigcherry/commit/2c91431d3045f31ae6ca4d0acc79950bf3e43c36))


### Performance

* **moe-remote:** the finish kernel makes the combined step's tail wait ([#3125](https://github.com/audiagentic/bigcherry/issues/3125)) ([f609405](https://github.com/audiagentic/bigcherry/commit/f6094057d64969ae940247f48c65a238fc0b5d0a))

## [2.84.6](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.84.5...bc-platform-2.84.6) (2026-12-17)


### Performance

* **moe-remote:** prepare a decode-sized merge in one dispatch ([#3124](https://github.com/audiagentic/bigcherry/issues/3124)) ([ae882c9](https://github.com/audiagentic/bigcherry/commit/ae882c9bfbc8a42ffb01fc30b27b999998d950a9))

## [2.84.5](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.84.4...bc-platform-2.84.5) (2026-12-17)


### Fixes

* **moe-remote:** ask a native lane's progress through a Radiance event, not hipStreamQuery ([#3122](https://github.com/audiagentic/bigcherry/issues/3122)) ([9fc6504](https://github.com/audiagentic/bigcherry/commit/9fc65042ead0a6ab8b0cfdd96a1fae9f20477dab))


### Performance

* **radiance:** the W4 GEMV zeroes its own unrouted rows instead of a second dispatch ([#3117](https://github.com/audiagentic/bigcherry/issues/3117)) ([4664dfe](https://github.com/audiagentic/bigcherry/commit/4664dfe9012a4eb3f6be7dac014d7b3f30d8194f))

## [2.84.4](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.84.3...bc-platform-2.84.4) (2026-12-16)


### Fixes

* **moe-remote:** a combining helper watches its own stream while it waits for chunks ([#3115](https://github.com/audiagentic/bigcherry/issues/3115)) ([3ed0215](https://github.com/audiagentic/bigcherry/commit/3ed0215e2aab3da33323f18f9ade84075eca6ddc))

## [2.84.3](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.84.2...bc-platform-2.84.3) (2026-12-16)


### Fixes

* **moe-remote:** sync the publish block between its system fence and the sequence stores ([#3111](https://github.com/audiagentic/bigcherry/issues/3111)) ([adf4d63](https://github.com/audiagentic/bigcherry/commit/adf4d638df7c757faa2a17bc00dd65fde1a5f1d6))

## [2.84.2](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.84.1...bc-platform-2.84.2) (2026-12-16)


### Fixes

* **moe-remote:** a native helper marks its chunks on every large request ([#3107](https://github.com/audiagentic/bigcherry/issues/3107)) ([18b6ec8](https://github.com/audiagentic/bigcherry/commit/18b6ec87e497c3422d1201c756a1de3875498ebd))

## [2.84.1](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.84.0...bc-platform-2.84.1) (2026-12-16)


### Fixes

* **moe-remote:** the pre-queued helper stamps a request's start when it is released ([#3100](https://github.com/audiagentic/bigcherry/issues/3100)) ([b250ace](https://github.com/audiagentic/bigcherry/commit/b250ace906a7025e348e3013128a7eb0ece07574))

## [2.84.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.83.0...bc-platform-2.84.0) (2026-12-16)


### New and changed

* **moe-remote:** the native pre-queue serves several helpers and combine ([#3092](https://github.com/audiagentic/bigcherry/issues/3092)) ([fb08ed6](https://github.com/audiagentic/bigcherry/commit/fb08ed6d092d418d89e594c611cec751c11859b9))

## [2.83.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.82.6...bc-platform-2.83.0) (2026-12-16)


### New and changed

* **archs:** a 7900 XTX helper accepts IQ8R experts ([#3088](https://github.com/audiagentic/bigcherry/issues/3088)) ([9331971](https://github.com/audiagentic/bigcherry/commit/9331971459f66805e1c68a55486797375e7e1d4f))

## [2.82.6](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.82.5...bc-platform-2.82.6) (2026-12-16)


### Fixes

* **configs:** list libr4d-bc in the single-card Qwen4 IQ4R config, which admission requires ([#3086](https://github.com/audiagentic/bigcherry/issues/3086)) ([b69a07a](https://github.com/audiagentic/bigcherry/commit/b69a07aeed3554f2fc6e8c6113f90c668194650e))

## [2.82.5](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.82.4...bc-platform-2.82.5) (2026-12-16)


### Performance

* **moe-remote:** publish a step's helper requests with one routes pass and one system fence ([#3079](https://github.com/audiagentic/bigcherry/issues/3079)) ([4346544](https://github.com/audiagentic/bigcherry/commit/4346544fe14e49ee0e005b6ffbd55987ca98bcd2))

## [2.82.4](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.82.3...bc-platform-2.82.4) (2026-12-16)


### Fixes

* **radiance:** a port the engine cannot bind does not discard the stored plan ([#3071](https://github.com/audiagentic/bigcherry/issues/3071)) ([9c03527](https://github.com/audiagentic/bigcherry/commit/9c0352767a3ce101a75d6e09b84309ade5b535e4))
* **tools:** Gate E serves on a free port, not the shipped config's ([#3074](https://github.com/audiagentic/bigcherry/issues/3074)) ([b23631f](https://github.com/audiagentic/bigcherry/commit/b23631f1a42583077c2df19e09f5d3937f242373))

## [2.82.3](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.82.2...bc-platform-2.82.3) (2026-12-16)


### Fixes

* **radiance:** the helper's W4 selection takes the owned Gemv row on gfx1100 and gfx1201 ([#3067](https://github.com/audiagentic/bigcherry/issues/3067)) ([523d6a0](https://github.com/audiagentic/bigcherry/commit/523d6a05dc1802bc6f1b9368fbc480255b89f954))

## [2.82.2](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.82.1...bc-platform-2.82.2) (2026-12-16)


### Fixes

* **radiance:** bc-serve records-migrate refuses a --root that is not a directory ([#3063](https://github.com/audiagentic/bigcherry/issues/3063)) ([50746b0](https://github.com/audiagentic/bigcherry/commit/50746b0396d2b12b2bb9433ea948a6656a73a8de))

## [2.82.1](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.82.0...bc-platform-2.82.1) (2026-12-16)


### Fixes

* owned W4 Gemv kernel keeps the private kernel's FMA contraction under -ffp-contract=off ([#3057](https://github.com/audiagentic/bigcherry/issues/3057)) ([fc866dd](https://github.com/audiagentic/bigcherry/commit/fc866ddd8e368432f899429f048832b41be21325))

## [2.82.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.81.0...bc-platform-2.82.0) (2026-12-16)


### New and changed

* libr3d-bc owned W4 Gemv row for gfx1100 ([#3052](https://github.com/audiagentic/bigcherry/issues/3052)) ([ea6a659](https://github.com/audiagentic/bigcherry/commit/ea6a659d4f998a8a511725af6274e3260f9838f5))

## [2.81.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.80.9...bc-platform-2.81.0) (2026-12-16)


### New and changed

* libr4d-bc owned W4 Gemv row for gfx1201 ([#3049](https://github.com/audiagentic/bigcherry/issues/3049)) ([10c6a1e](https://github.com/audiagentic/bigcherry/commit/10c6a1e5ca2334c1dde66efc50488db34a9f0d57))

## [2.80.9](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.80.8...bc-platform-2.80.9) (2026-12-16)


### Performance

* owned W4 row gets a streaming Gemv form for M up to 9 ([#3040](https://github.com/audiagentic/bigcherry/issues/3040)) ([2524c8b](https://github.com/audiagentic/bigcherry/commit/2524c8b63f86434575972426c6ed40474cdf059b))
* owned W4 row takes the Gemv form up to M=24 ([#3043](https://github.com/audiagentic/bigcherry/issues/3043)) ([5446af8](https://github.com/audiagentic/bigcherry/commit/5446af8871255959f2d35760ddf1c80511822e2d))

## [2.80.8](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.80.7...bc-platform-2.80.8) (2026-12-16)


### Performance

* **configs:** drop the authored host pool seed from the tp2 Qwen4 and single-card Flash-Next configs ([#3016](https://github.com/audiagentic/bigcherry/issues/3016)) ([e1a4a2d](https://github.com/audiagentic/bigcherry/commit/e1a4a2d6a567d307ed2aef490ba2e8b259782db5))

## [2.80.7](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.80.6...bc-platform-2.80.7) (2026-12-16)


### Performance

* **serving:** derive a zero host pool where the engine card keeps every unowned expert ([#3012](https://github.com/audiagentic/bigcherry/issues/3012)) ([6760145](https://github.com/audiagentic/bigcherry/commit/67601456f879f873277f95585eb960094a159102))

## [2.80.6](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.80.5...bc-platform-2.80.6) (2026-12-16)


### Performance

* **configs:** let the owner derive the single-card Qwen4 IQ4R host pool ([#3006](https://github.com/audiagentic/bigcherry/issues/3006)) ([503858d](https://github.com/audiagentic/bigcherry/commit/503858d7163e144e8621a5e5c1b293ec32b00477))

## [2.80.5](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.80.4...bc-platform-2.80.5) (2026-12-16)


### Performance

* **serving:** size the host pool without experts the engine card can keep ([#3007](https://github.com/audiagentic/bigcherry/issues/3007)) ([81cd41d](https://github.com/audiagentic/bigcherry/commit/81cd41d247c1e40e5963f127531175e62150892c))

## [2.80.4](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.80.3...bc-platform-2.80.4) (2026-12-16)


### Performance

* **configs:** drop the libr4d-bc overlay from the single-card Qwen4 IQ4R kernel list ([#3000](https://github.com/audiagentic/bigcherry/issues/3000)) ([5b3b964](https://github.com/audiagentic/bigcherry/commit/5b3b9642726bebf08525fd138206d0b9077f9460))

## [2.80.3](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.80.2...bc-platform-2.80.3) (2026-12-16)


### Performance

* **configs:** serve the single-card Qwen4 IQ4R config with the n-gram table in RAM and an adaptive window ([#2997](https://github.com/audiagentic/bigcherry/issues/2997)) ([8ab800e](https://github.com/audiagentic/bigcherry/commit/8ab800e4f4efd6dd022a033592e74cdf8a6a2cd6))

## [2.80.2](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.80.1...bc-platform-2.80.2) (2026-12-15)


### Performance

* **libr3d-bc:** store Qwen4 IQ8R int8 expert weights in 64x128 tiles ([#2984](https://github.com/audiagentic/bigcherry/issues/2984)) ([db2ec42](https://github.com/audiagentic/bigcherry/commit/db2ec42cc94dcbd5e2083955fbb78cb053e1f08e))

## [2.80.1](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.80.0...bc-platform-2.80.1) (2026-12-15)


### Fixes

* **release:** say why a tag older than the profile list cannot be bundled ([#2989](https://github.com/audiagentic/bigcherry/issues/2989)) ([8e26a59](https://github.com/audiagentic/bigcherry/commit/8e26a59ad5b03d758b44865ed2fef4225a6ab6b7))

## [2.80.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.79.1...bc-platform-2.80.0) (2026-12-15)


### New and changed

* **configs:** ship qwen4-tp2-xtx-iq8r, the measured IQ8R layout without helpers ([#2974](https://github.com/audiagentic/bigcherry/issues/2974)) ([e5b3af8](https://github.com/audiagentic/bigcherry/commit/e5b3af811b4d03899effe6e9d4fa1d0c52ab31c0))

## [2.79.1](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.79.0...bc-platform-2.79.1) (2026-12-15)


### Performance

* **moe-remote:** mark a step's routes with one thread group per helper ([#2979](https://github.com/audiagentic/bigcherry/issues/2979)) ([de0be9b](https://github.com/audiagentic/bigcherry/commit/de0be9b7e06b24d4182e1afa897aeecad0cc866b))

## [2.79.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.78.0...bc-platform-2.79.0) (2026-12-15)


### New and changed

* **serving:** derive the tail helper's budget share from calibration records ([#2964](https://github.com/audiagentic/bigcherry/issues/2964)) ([e87bb2b](https://github.com/audiagentic/bigcherry/commit/e87bb2b04a663baca6543264d329f48ce946acae))

## [2.78.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.77.0...bc-platform-2.78.0) (2026-12-15)


### New and changed

* **radiance:** diagnostics options time the engine's dispatches (aql-stamp, aql-stamp-out) ([#2943](https://github.com/audiagentic/bigcherry/issues/2943)) ([d1ba598](https://github.com/audiagentic/bigcherry/commit/d1ba598fc464accb8dc3e078605e7a07ca5fbc89))

## [2.77.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.76.0...bc-platform-2.77.0) (2026-12-15)


### New and changed

* **radiance:** declare the heat file's form so a raw count file is never read as hot-first ([#2935](https://github.com/audiagentic/bigcherry/issues/2935)) ([ff5148b](https://github.com/audiagentic/bigcherry/commit/ff5148b3da5aea840f95ed8b14c15ad930ae49f3))

## [2.76.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.75.2...bc-platform-2.76.0) (2026-12-15)


### New and changed

* **tools:** record the source commit and dirty state in build metadata; add build-commit reader ([#2936](https://github.com/audiagentic/bigcherry/issues/2936)) ([c31ddd2](https://github.com/audiagentic/bigcherry/commit/c31ddd261de85d00afd7f9ef062c840da230a41d))

## [2.75.2](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.75.1...bc-platform-2.75.2) (2026-12-15)


### Fixes

* **radiance:** count each engine-first measure's host pool changes on its own (RUM36) ([#2933](https://github.com/audiagentic/bigcherry/issues/2933)) ([d926f20](https://github.com/audiagentic/bigcherry/commit/d926f20b347819e8b47a23674745e977b5313e74))

## [2.75.1](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.75.0...bc-platform-2.75.1) (2026-12-15)


### Fixes

* **radiance:** refuse the helper keys that had no effect and remove the shelved queue warm-up ([#2927](https://github.com/audiagentic/bigcherry/issues/2927)) ([eb5a320](https://github.com/audiagentic/bigcherry/commit/eb5a3206f022415f7e0421cee957f2c9adde9b19))


### Performance

* **radiance:** upload the native helper's ids and weights from pinned memory ([#2929](https://github.com/audiagentic/bigcherry/issues/2929)) ([f8c90df](https://github.com/audiagentic/bigcherry/commit/f8c90dfb65625976fb0ba6987827d0c37e22ccc7))

## [2.75.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.74.2...bc-platform-2.75.0) (2026-12-15)


### New and changed

* **radiance:** time the native helper's submission stages in the lane trace (RAD40) ([#2924](https://github.com/audiagentic/bigcherry/issues/2924)) ([0959305](https://github.com/audiagentic/bigcherry/commit/09593050a8f70ce288a8c94c598802d541637a7c))

## [2.74.2](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.74.1...bc-platform-2.74.2) (2026-12-15)


### Fixes

* **radiance:** keep the helpers' experts when the engine ranks could hold every one (RUM36) ([#2920](https://github.com/audiagentic/bigcherry/issues/2920)) ([0f2bc85](https://github.com/audiagentic/bigcherry/commit/0f2bc850e8f6f03a3dbf45907f2875369b8107e7))
* **radiance:** take the helper lane trace in serve --lab-experiment again (ENG05) ([#2917](https://github.com/audiagentic/bigcherry/issues/2917)) ([1196664](https://github.com/audiagentic/bigcherry/commit/1196664b41a8bd9c1d2a56768cfbcc9ac0e36fff))

## [2.74.1](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.74.0...bc-platform-2.74.1) (2026-12-15)


### Fixes

* **radiance:** give a remote-MoE helper all of the engine's expert math (RUM38) ([#2914](https://github.com/audiagentic/bigcherry/issues/2914)) ([942b9c7](https://github.com/audiagentic/bigcherry/commit/942b9c7d595928a3e38481b1c73fc7f468c76d6d))

## [2.74.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.73.5...bc-platform-2.74.0) (2026-12-15)


### New and changed

* **serving:** find calibration records by card layout and model name ([#2900](https://github.com/audiagentic/bigcherry/issues/2900)) ([5e0686d](https://github.com/audiagentic/bigcherry/commit/5e0686d615a78daefae0d7be0e96f24aeaa01d02))

## [2.73.5](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.73.4...bc-platform-2.73.5) (2026-12-15)


### Fixes

* **radiance:** a 7900 XTX helper loads libr3d after libr3d-bc ([#2896](https://github.com/audiagentic/bigcherry/issues/2896)) ([864b08b](https://github.com/audiagentic/bigcherry/commit/864b08bf88d6ac452ecb40f87d9222e49574afe4))

## [2.73.4](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.73.3...bc-platform-2.73.4) (2026-12-15)


### Fixes

* **moe-remote:** the helper selects IQ8R and IQR rows with their own format ([#2887](https://github.com/audiagentic/bigcherry/issues/2887)) ([df2de7c](https://github.com/audiagentic/bigcherry/commit/df2de7c21513d6790e354f899a865f6f54ad6ac4))

## [2.73.3](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.73.2...bc-platform-2.73.3) (2026-12-15)


### Fixes

* **radiance:** publish the native int8 pair for IQR experts as for IQ8R ([#2878](https://github.com/audiagentic/bigcherry/issues/2878)) ([a339a89](https://github.com/audiagentic/bigcherry/commit/a339a892124ee641a844fd2419cdac6d71280a75))

## [2.73.2](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.73.1...bc-platform-2.73.2) (2026-12-14)


### Fixes

* **moe-remote:** IQR helper reads the int8 pair and states a_group to the registry ([#2874](https://github.com/audiagentic/bigcherry/issues/2874)) ([6f2a12a](https://github.com/audiagentic/bigcherry/commit/6f2a12aa3b56419aca51a5fd17adf602a2eebb47))

## [2.73.1](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.73.0...bc-platform-2.73.1) (2026-12-14)


### Reverts

* **calibration:** hold observations_per_heat_delta until a validation window gives a qualified record ([#2867](https://github.com/audiagentic/bigcherry/issues/2867)) ([c2b0116](https://github.com/audiagentic/bigcherry/commit/c2b01167732b7798c6cab732af1e41914610886a))

## [2.73.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.72.1...bc-platform-2.73.0) (2026-12-14)


### New and changed

* **calibration:** record measured observations per heat delta for min_samples ([#2854](https://github.com/audiagentic/bigcherry/issues/2854)) ([9b57c94](https://github.com/audiagentic/bigcherry/commit/9b57c94960ee9650534873a2c8dd956fe16d360a))

## [2.72.1](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.72.0...bc-platform-2.72.1) (2026-12-14)


### Fixes

* **serving:** calibrate seeds a zero-byte store with the empty-store header ([#2824](https://github.com/audiagentic/bigcherry/issues/2824)) ([b58fe38](https://github.com/audiagentic/bigcherry/commit/b58fe384b133a37b122714ec860ddca9ba1c6d6c))

## [2.72.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.71.5...bc-platform-2.72.0) (2026-12-14)


### New and changed

* **serving:** bc-serve calibrate records the live-placement calibration into a named store ([#2819](https://github.com/audiagentic/bigcherry/issues/2819)) ([6d9f90a](https://github.com/audiagentic/bigcherry/commit/6d9f90aeff9940c6ce3559e627521fac9cae212e))

## [2.71.5](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.71.4...bc-platform-2.71.5) (2026-12-14)


### Fixes

* **radiance:** restore libr3d-bc hc_write_read_e4m3_bc so Qwen4's hc weights have one form ([#2813](https://github.com/audiagentic/bigcherry/issues/2813)) ([0e5f0d9](https://github.com/audiagentic/bigcherry/commit/0e5f0d966861330818762ded543b914543c43f1c))

## [2.71.4](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.71.3...bc-platform-2.71.4) (2026-12-13)


### Fixes

* **lab:** Gate E waits for the start to finish instead of a fixed 600 s ([#2793](https://github.com/audiagentic/bigcherry/issues/2793)) ([bb4798e](https://github.com/audiagentic/bigcherry/commit/bb4798eed30cff877ec10fa1f07177f2be0dbc9b))

## [2.71.3](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.71.2...bc-platform-2.71.3) (2026-12-13)


### Fixes

* **radiance:** shipped configs name libgeneric with libgeneric_gfx11, behind the chip libraries ([#2786](https://github.com/audiagentic/bigcherry/issues/2786)) ([29374b4](https://github.com/audiagentic/bigcherry/commit/29374b41d52591c6f1193bd4ce0c6b6e4f39b494))

## [2.71.2](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.71.1...bc-platform-2.71.2) (2026-12-13)


### Fixes

* **radiance:** list libr3d in every shipped config that names libr3d-bc ([#2781](https://github.com/audiagentic/bigcherry/issues/2781)) ([14902bc](https://github.com/audiagentic/bigcherry/commit/14902bcd90489c0ca5dde9be0848c320fdfbc02e))
* **radiance:** the gfx1030 helper resolves its MoE pins from libr2d-bc ([#2784](https://github.com/audiagentic/bigcherry/issues/2784)) ([8b9b263](https://github.com/audiagentic/bigcherry/commit/8b9b263a7d22f7c4ce62b849505a47193fb42ee0))

## [2.71.1](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.71.0...bc-platform-2.71.1) (2026-12-13)


### Fixes

* **lab:** unit harness selftest edit anchors follow the pinned selftest ([#2773](https://github.com/audiagentic/bigcherry/issues/2773)) ([e206e6c](https://github.com/audiagentic/bigcherry/commit/e206e6cce2a9d841ecc1c9e89c53582c19ce0482))
* **radiance:** libr2d-bc declares the quantiser's op schema ([#2777](https://github.com/audiagentic/bigcherry/issues/2777)) ([5c35f05](https://github.com/audiagentic/bigcherry/commit/5c35f05dfd8fa056d24f35cad720ef29c3cb02c4))

## [2.71.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.70.0...bc-platform-2.71.0) (2026-12-12)


### New and changed

* **radiance:** typed diagnostics options set the engine's op oracle (x-bigcherry.diagnostics.op-oracle, op-oracle-from, op-oracle-max) ([#2730](https://github.com/audiagentic/bigcherry/issues/2730)) ([377eced](https://github.com/audiagentic/bigcherry/commit/377eced39edbe174422baf74b651ee05d252f6c8))

## [2.70.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.69.1...bc-platform-2.70.0) (2026-12-12)


### New and changed

* **radiance:** typed diagnostics options set the engine's buffer probe and log level (x-bigcherry.diagnostics.probe-buffers, log-level) ([#2714](https://github.com/audiagentic/bigcherry/issues/2714)) ([b55dfb5](https://github.com/audiagentic/bigcherry/commit/b55dfb5fe621847d4fc85692b5e85f61bb343a2c))


### Fixes

* **radiance:** restore the 8-rank exact collective row removed with the unreached rows ([#2717](https://github.com/audiagentic/bigcherry/issues/2717)) ([c52c3b4](https://github.com/audiagentic/bigcherry/commit/c52c3b459e31d2fbba6d148600af0714df6fa6ac))

## [2.69.1](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.69.0...bc-platform-2.69.1) (2026-12-11)


### Fixes

* **radiance:** recheck host room after the helpers are up ([#2701](https://github.com/audiagentic/bigcherry/issues/2701)) ([631f4f3](https://github.com/audiagentic/bigcherry/commit/631f4f3159e46fd8782ca22cf9d85ed5e140270d))

## [2.69.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.68.1...bc-platform-2.69.0) (2026-12-11)


### New and changed

* **radiance:** build native libr2d for gfx1030 (RUM32 D2-1) ([#2698](https://github.com/audiagentic/bigcherry/issues/2698)) ([c07bc36](https://github.com/audiagentic/bigcherry/commit/c07bc3615538aba12b8c6a4325e4aaf4efb6d3c9))
* **radiance:** serve DeepSeek rows on gfx1100 through libr3d-bc ([#2693](https://github.com/audiagentic/bigcherry/issues/2693)) ([ad4530b](https://github.com/audiagentic/bigcherry/commit/ad4530b0deace84d38688907ea68abfedd926e20))

## [2.68.1](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.68.0...bc-platform-2.68.1) (2026-12-11)


### Fixes

* **release:** pin-bump checks the selected recipe first; production rejects diagnostic patches ([#2689](https://github.com/audiagentic/bigcherry/issues/2689)) ([1c48d90](https://github.com/audiagentic/bigcherry/commit/1c48d90ab9d53b7e2815d465a41013ca9e6d64f0))

## [2.68.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.67.1...bc-platform-2.68.0) (2026-12-10)


### New and changed

* **radiance:** lab-experiment takes an observe-mode epoch cycle; evidence for the prequeue under epoch cycles (RHP11) ([#2666](https://github.com/audiagentic/bigcherry/issues/2666)) ([f393652](https://github.com/audiagentic/bigcherry/commit/f3936525a72c2f07b1aaf5c3599418a7b334148e))

## [2.67.1](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.67.0...bc-platform-2.67.1) (2026-12-10)


### Reverts

* **radiance:** restore single-pass planning, the RUM36 two-pass breaks Flash-Next ([#2660](https://github.com/audiagentic/bigcherry/issues/2660)) ([5d5bc88](https://github.com/audiagentic/bigcherry/commit/5d5bc88712194805d7e043ec7e0abfe6326cedb8))

## [2.67.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.66.0...bc-platform-2.67.0) (2026-12-10)


### New and changed

* **radiance:** engine-first expert ownership, two-pass session on per-rank room facts (RUM36) ([#2651](https://github.com/audiagentic/bigcherry/issues/2651)) ([8aeeb5f](https://github.com/audiagentic/bigcherry/commit/8aeeb5ffe7775931e8411007753ff71ba9fe238c))

## [2.66.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.65.0...bc-platform-2.66.0) (2026-12-10)


### New and changed

* **radiance:** pin v2.9.0 ([#2648](https://github.com/audiagentic/bigcherry/issues/2648)) ([48a3271](https://github.com/audiagentic/bigcherry/commit/48a327164a593880d692a567ca9f3165b2c03db5))

## [2.65.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.64.1...bc-platform-2.65.0) (2026-12-10)


### New and changed

* **bench:** decode-multiprompt-1stream workload compares builds on median ms/step over eight prompts ([#2645](https://github.com/audiagentic/bigcherry/issues/2645)) ([71e0a61](https://github.com/audiagentic/bigcherry/commit/71e0a61c100689225d16ea2ab12334aa2968dcf3))

## [2.64.1](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.64.0...bc-platform-2.64.1) (2026-12-10)


### Performance

* **build:** HIP -cuid is derived from the unit, so a new build plan reuses cached device compiles ([#2635](https://github.com/audiagentic/bigcherry/issues/2635)) ([b441845](https://github.com/audiagentic/bigcherry/commit/b4418453a8f1c36765ec793be47827a25e563750))

## [2.64.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.63.1...bc-platform-2.64.0) (2026-12-10)


### New and changed

* **radiance:** the kernel tune pin is a typed launcher env export (x-bigcherry.tuning.tune-pin -&gt; RADIANCE_TUNE); rad0022 retired ([#2629](https://github.com/audiagentic/bigcherry/issues/2629)) ([f66526c](https://github.com/audiagentic/bigcherry/commit/f66526cf1f1055f6053abe26b2ee92268afa3eb3))

## [2.63.1](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.63.0...bc-platform-2.63.1) (2026-12-10)


### Fixes

* **radiance:** rad0082 dead sweep removes both sites through the subtree removal (RUM49) ([#2621](https://github.com/audiagentic/bigcherry/issues/2621)) ([165fa89](https://github.com/audiagentic/bigcherry/commit/165fa8912c44d165c675a23ca5a606b880e15526))

## [2.63.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.62.0...bc-platform-2.63.0) (2026-12-10)


### New and changed

* **patch:** promote rad0101_qwen4_whole_expert_split ([#2616](https://github.com/audiagentic/bigcherry/issues/2616)) ([52ad2b5](https://github.com/audiagentic/bigcherry/commit/52ad2b53915a6cb12d9f04e554afa28bbb47e0cf))

## [2.62.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.61.0...bc-platform-2.62.0) (2026-12-10)


### New and changed

* **patch:** promote rad0102_native_device_weight_tables ([#2611](https://github.com/audiagentic/bigcherry/issues/2611)) ([b1b3861](https://github.com/audiagentic/bigcherry/commit/b1b3861d643617ccc0cc58c29046161f00e6daa3))

## [2.61.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.60.1...bc-platform-2.61.0) (2026-12-10)


### New and changed

* **radiance:** typed handoff.prequeue (auto|off) replaces the native prequeue build option ([#2604](https://github.com/audiagentic/bigcherry/issues/2604)) ([5586258](https://github.com/audiagentic/bigcherry/commit/5586258a372ed4f331228b96e8126b93d571dba1))

## [2.60.1](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.60.0...bc-platform-2.60.1) (2026-12-09)


### Fixes

* **radiance:** publish remote-MoE layer maps without holding declare for helper consumption ([#2593](https://github.com/audiagentic/bigcherry/issues/2593)) ([6798c9b](https://github.com/audiagentic/bigcherry/commit/6798c9b4b51ad5249597686102eeaa64bbe27e81))

## [2.60.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.59.0...bc-platform-2.60.0) (2026-12-09)


### New and changed

* **patch:** promote rad0108_gdn_update_scalar_bound_fused_norm ([#2584](https://github.com/audiagentic/bigcherry/issues/2584)) ([3636989](https://github.com/audiagentic/bigcherry/commit/36369895c4c125fef0e7a1d033ea769c9a6c639e))

## [2.59.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.58.1...bc-platform-2.59.0) (2026-12-09)


### New and changed

* **patch:** promote rad0107_gdn_update_scalar_bound ([#2572](https://github.com/audiagentic/bigcherry/issues/2572)) ([6de15ff](https://github.com/audiagentic/bigcherry/commit/6de15ff1971c9cb759f73530a50a2d4e74ed9d0e))

## [2.58.1](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.58.0...bc-platform-2.58.1) (2026-12-09)


### Performance

* **radiance:** one prepare dispatch for the fused-gather inject op (RHP25) ([#2565](https://github.com/audiagentic/bigcherry/issues/2565)) ([fd47a08](https://github.com/audiagentic/bigcherry/commit/fd47a08da369f78efdd9f5050a0e1842c0df8866))

## [2.58.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.57.0...bc-platform-2.58.0) (2026-12-09)


### New and changed

* **radiance:** drop a derived route histogram nothing consumes (RHP24) ([#2556](https://github.com/audiagentic/bigcherry/issues/2556)) ([3213918](https://github.com/audiagentic/bigcherry/commit/321391815b0b9a4a77c8753a2aba49bfdff02c82))

## [2.57.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.56.0...bc-platform-2.57.0) (2026-12-09)


### New and changed

* **radiance:** route observer promoted; histogram runs prune and count every layer (RHP24) ([#2550](https://github.com/audiagentic/bigcherry/issues/2550)) ([f58394d](https://github.com/audiagentic/bigcherry/commit/f58394d82ed54645d6f468e8d49757b7a2a2841e))

## [2.56.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.55.0...bc-platform-2.56.0) (2026-12-09)


### New and changed

* **radiance:** route observer extension point as an experiment (rad0106, RHP24) ([#2547](https://github.com/audiagentic/bigcherry/issues/2547)) ([073b7ca](https://github.com/audiagentic/bigcherry/commit/073b7ca63c97a45d0e1a0b48c48208a528a4a92b))

## [2.55.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.54.3...bc-platform-2.55.0) (2026-12-09)


### New and changed

* **radiance:** pin v2.7.0 ([#2531](https://github.com/audiagentic/bigcherry/issues/2531)) ([dae7bbd](https://github.com/audiagentic/bigcherry/commit/dae7bbd944687f9cc17e77a2fa880edfbb05f039))

## [2.54.3](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.54.2...bc-platform-2.54.3) (2026-12-09)


### Fixes

* **lab:** rad-kbench runners turn queue profiling on, so device timings are taken ([#2528](https://github.com/audiagentic/bigcherry/issues/2528)) ([6513fce](https://github.com/audiagentic/bigcherry/commit/6513fce81559d6d0063d35fa266869e99f0c13e7))


### Performance

* **radiance:** 27B TP3 drafts 7 tokens for one request, 3 from two ([#2522](https://github.com/audiagentic/bigcherry/issues/2522)) ([2f82161](https://github.com/audiagentic/bigcherry/commit/2f821611f3870cab2bbd3c3a54fd4b85ba81dfd3))

## [2.54.2](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.54.1...bc-platform-2.54.2) (2026-12-08)


### Fixes

* **radiance:** prune remote MoE operators from local-only layers; restore Qwen4's int8 MoE rows ([#2511](https://github.com/audiagentic/bigcherry/issues/2511)) ([8ea046e](https://github.com/audiagentic/bigcherry/commit/8ea046e104978d11e62a9fd38bb10dd8450570b4))

## [2.54.1](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.54.0...bc-platform-2.54.1) (2026-12-08)


### Fixes

* **radiance:** rewind the native prequeue claim after a drained park ([#2503](https://github.com/audiagentic/bigcherry/issues/2503)) ([4415b91](https://github.com/audiagentic/bigcherry/commit/4415b91fdfa12032773da6398f8155db8756321f))

## [2.54.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.53.0...bc-platform-2.54.0) (2026-12-08)


### New and changed

* **radiance:** opt-in native IQ8R prequeue helper caller (ENG11 stage 1) ([#2484](https://github.com/audiagentic/bigcherry/issues/2484)) ([0fead0c](https://github.com/audiagentic/bigcherry/commit/0fead0cfccf757526509aa127e15e7e553581855))
* **radiance:** remove libr3; libr3d-bc serves gfx1100 (RCS29 S14) ([#2490](https://github.com/audiagentic/bigcherry/issues/2490)) ([9cccc50](https://github.com/audiagentic/bigcherry/commit/9cccc50034aa8a3f879dfa0e08eaab9df86755e8))

## [2.53.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.52.0...bc-platform-2.53.0) (2026-12-08)


### New and changed

* **radiance:** opt-in DFlash2 candidate capture and offline tree-gain estimate (ENG14) ([#2487](https://github.com/audiagentic/bigcherry/issues/2487)) ([3a0d351](https://github.com/audiagentic/bigcherry/commit/3a0d3510cbe6f4a9a87d3d43c8666ca3ed7c0497))
* **radiance:** opt-in Qwen4 tree admission guard and tree-attention declaration (ENG12) ([#2482](https://github.com/audiagentic/bigcherry/issues/2482)) ([7f5616f](https://github.com/audiagentic/bigcherry/commit/7f5616fd68afa7c7204a082f0c0c78429a6d0197))

## [2.52.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.51.1...bc-platform-2.52.0) (2026-12-08)


### New and changed

* **radiance:** staged inputs for the managed Qwen4 d3 baseline (ENG11) ([#2481](https://github.com/audiagentic/bigcherry/issues/2481)) ([fe21865](https://github.com/audiagentic/bigcherry/commit/fe21865df348ceccecaf63177fbc674092465ea8))

## [2.51.1](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.51.0...bc-platform-2.51.1) (2026-12-08)


### Fixes

* **libr3d-bc:** a kernel list without libr3 keeps its generic rows (RCS29) ([#2466](https://github.com/audiagentic/bigcherry/issues/2466)) ([a1d55cd](https://github.com/audiagentic/bigcherry/commit/a1d55cdc058bb94cfbaa7497873118c33d1fff43))
* **radiance:** libr3d-bc's collective rows match libr4d for mixed-card ranks (RCS29) ([#2475](https://github.com/audiagentic/bigcherry/issues/2475)) ([1547ac7](https://github.com/audiagentic/bigcherry/commit/1547ac739803459b0751f669c4267a15785a92f3))

## [2.51.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.50.1...bc-platform-2.51.0) (2026-12-08)


### New and changed

* **radiance:** libr3d-bc declares libr3's op schemas itself (RCS29) ([#2463](https://github.com/audiagentic/bigcherry/issues/2463)) ([c3adba5](https://github.com/audiagentic/bigcherry/commit/c3adba5bbef5f919b03de9d1c059adf9c4057d25))

## [2.50.1](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.50.0...bc-platform-2.50.1) (2026-12-08)


### Fixes

* **libr3d-bc:** had_quant_act_fp8_bc uses libr4d's row, not a launcher that rescales twice ([#2458](https://github.com/audiagentic/bigcherry/issues/2458)) ([d82d93f](https://github.com/audiagentic/bigcherry/commit/d82d93f66431b22239f40c09ac9dd587539944a2))

## [2.50.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.49.0...bc-platform-2.50.0) (2026-12-08)


### New and changed

* **radiance:** register experimental device-owned weight tables ([#2454](https://github.com/audiagentic/bigcherry/issues/2454)) ([538023f](https://github.com/audiagentic/bigcherry/commit/538023ffb954e7a96b9e848d4440ad2f14dd8ba7))

## [2.49.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.48.13...bc-platform-2.49.0) (2026-12-08)


### New and changed

* **radiance:** prepare opt-in Qwen4 whole-expert ownership ([#2453](https://github.com/audiagentic/bigcherry/issues/2453)) ([4bcb271](https://github.com/audiagentic/bigcherry/commit/4bcb2712cce1cfa1f69e589f148a8c918ec316be))

## [2.48.13](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.48.12...bc-platform-2.48.13) (2026-12-08)


### Fixes

* **radiance:** consolidate Qwen4 helper accounting and admission checks ([#2445](https://github.com/audiagentic/bigcherry/issues/2445)) ([e158fd5](https://github.com/audiagentic/bigcherry/commit/e158fd581662f2db6cdaa4a9000ac0e6af3bee4f))

## [2.48.12](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.48.11...bc-platform-2.48.12) (2026-12-08)


### Fixes

* **radiance:** admit configured helper small-lane classes ([#2441](https://github.com/audiagentic/bigcherry/issues/2441)) ([bc0eae5](https://github.com/audiagentic/bigcherry/commit/bc0eae576a190d180677e849e8dae2d8f09aeadf))

## [2.48.11](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.48.10...bc-platform-2.48.11) (2026-12-08)


### Fixes

* **ci:** key component_scheduler.py in the radiance build inputs ([#2431](https://github.com/audiagentic/bigcherry/issues/2431)) ([f652116](https://github.com/audiagentic/bigcherry/commit/f652116359402f48059140314cea123920523624))

## [2.48.10](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.48.9...bc-platform-2.48.10) (2026-12-08)


### Fixes

* **build:** the build plan id covers the shim headers and r3_rewrite.py the components compile with ([#2419](https://github.com/audiagentic/bigcherry/issues/2419)) ([21de9c1](https://github.com/audiagentic/bigcherry/commit/21de9c10fa257a63893fec823ca54d70818681ae))

## [2.48.9](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.48.8...bc-platform-2.48.9) (2026-12-08)


### Fixes

* **radiance:** the replay room VRAM refusal names the rank, card and both figures ([#2413](https://github.com/audiagentic/bigcherry/issues/2413)) ([f27e5ed](https://github.com/audiagentic/bigcherry/commit/f27e5ed3710f4971f9f59cf10e5a0be2c92b8592))

## [2.48.8](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.48.7...bc-platform-2.48.8) (2026-12-07)


### Fixes

* **radiance:** key the stored plan on every native YAML option the engine states ([#2410](https://github.com/audiagentic/bigcherry/issues/2410)) ([d077270](https://github.com/audiagentic/bigcherry/commit/d077270f9e0b400d95441e46794efe2344ad6e73))

## [2.48.7](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.48.6...bc-platform-2.48.7) (2026-12-07)


### Fixes

* **radiance:** an encoder pass needs no remote-MoE admission ticket ([#2400](https://github.com/audiagentic/bigcherry/issues/2400)) ([451ef46](https://github.com/audiagentic/bigcherry/commit/451ef46389148a6572b0ac53ae2c5e3d42e958b1))

## [2.48.6](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.48.5...bc-platform-2.48.6) (2026-12-07)


### Fixes

* **radiance:** enforce libr3d-bc registry parity in component CI ([#2397](https://github.com/audiagentic/bigcherry/issues/2397)) ([4847759](https://github.com/audiagentic/bigcherry/commit/48477599b45b571709067d617678fae51c602d6a))

## [2.48.5](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.48.4...bc-platform-2.48.5) (2026-12-07)


### Fixes

* **radiance:** hc_read_e4m3_bc chains like the libr3 row it replaces (Qwen4 decode +4.3%) ([#2394](https://github.com/audiagentic/bigcherry/issues/2394)) ([f4de6c6](https://github.com/audiagentic/bigcherry/commit/f4de6c68d74524a2d1f9070430f6b4589674344d))

## [2.48.4](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.48.3...bc-platform-2.48.4) (2026-12-07)


### Fixes

* **build:** retry a failed remote git clone or fetch of the upstream source ([#2369](https://github.com/audiagentic/bigcherry/issues/2369)) ([99a1164](https://github.com/audiagentic/bigcherry/commit/99a116423cdc7cf5bff5bf5e9e34c22387bb6798))

## [2.48.3](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.48.2...bc-platform-2.48.3) (2026-12-07)


### Fixes

* **radiance:** rad0100 DFlash2 fold at head_dim 128 only where a fused row serves the KV dtype (serving-core) ([#2358](https://github.com/audiagentic/bigcherry/issues/2358)) ([1708d7d](https://github.com/audiagentic/bigcherry/commit/1708d7d0b96b9f1e8dd5c7ed3eed491442277783))

## [2.48.2](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.48.1...bc-platform-2.48.2) (2026-12-07)


### Fixes

* **radiance:** rad0100 DFlash2 fold at head_dim 128 only where a fused row serves the KV dtype ([#2357](https://github.com/audiagentic/bigcherry/issues/2357)) ([ad64213](https://github.com/audiagentic/bigcherry/commit/ad64213bf42b9d5dace3f4a5e5ea0cf67d550781))

## [2.48.1](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.48.0...bc-platform-2.48.1) (2026-12-07)


### Fixes

* **radiance:** rad0098 explicit cards or rank list exempt from the 2.6.0 one-architecture TP rule (serving-core) ([#2353](https://github.com/audiagentic/bigcherry/issues/2353)) ([7222d89](https://github.com/audiagentic/bigcherry/commit/7222d8993a41df88cd6757f453a1f03f3209c72d))

## [2.48.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.47.1...bc-platform-2.48.0) (2026-12-07)


### New and changed

* **radiance:** bump the pin to Radiance 2.6.0 ([#2335](https://github.com/audiagentic/bigcherry/issues/2335)) ([5e93ab2](https://github.com/audiagentic/bigcherry/commit/5e93ab2df244a89e14c250205ce45884e3f5ce8c))

## [2.47.1](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.47.0...bc-platform-2.47.1) (2026-12-07)


### Fixes

* **radiance:** release config list, kernel order and row-count tests ([#2340](https://github.com/audiagentic/bigcherry/issues/2340)) ([250e888](https://github.com/audiagentic/bigcherry/commit/250e8888d013475c64e185581eb8ff0fedce8c89))

## [2.47.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.46.0...bc-platform-2.47.0) (2026-12-07)


### New and changed

* **radiance:** hc_read row for gfx1100 in libr3d-bc, no register spills ([#2334](https://github.com/audiagentic/bigcherry/issues/2334)) ([c05fc41](https://github.com/audiagentic/bigcherry/commit/c05fc412812bbd89b1604a13ef77ffc70a78f40c))

## [2.46.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.45.0...bc-platform-2.46.0) (2026-12-06)


### New and changed

* **radiance:** the release carries upstream libr3d, built unchanged (RUM34) ([#2306](https://github.com/audiagentic/bigcherry/issues/2306)) ([833f7c1](https://github.com/audiagentic/bigcherry/commit/833f7c1bfc9c8f078a94b7c58a888f86d1be1f6e))

## [2.45.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.44.0...bc-platform-2.45.0) (2026-12-06)


### New and changed

* **radiance:** register gfx1100 Hadamard FP8 row ([#2298](https://github.com/audiagentic/bigcherry/issues/2298)) ([6d30d37](https://github.com/audiagentic/bigcherry/commit/6d30d374c7838cc8b6940a6e5be7e6e9b8e0df68))

## [2.44.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.43.0...bc-platform-2.44.0) (2026-12-06)


### New and changed

* **radiance:** register wide IQ8R tiled libr3d-bc row ([#2293](https://github.com/audiagentic/bigcherry/issues/2293)) ([ade7257](https://github.com/audiagentic/bigcherry/commit/ade7257b44ac6de6c8815d9358d8091f7aad6135))

## [2.43.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.42.0...bc-platform-2.43.0) (2026-12-06)


### New and changed

* **radiance:** libr2d-bc, the rotated FP8 activation quantiser row for gfx1030 (RUM32) ([#2283](https://github.com/audiagentic/bigcherry/issues/2283)) ([05658f2](https://github.com/audiagentic/bigcherry/commit/05658f2b15983df77859d2583adac7ebe38dc557))
* **radiance:** scaffold the libr3d-bc IQ8R plugin (RUM32) ([#2284](https://github.com/audiagentic/bigcherry/issues/2284)) ([1aaf611](https://github.com/audiagentic/bigcherry/commit/1aaf61191c2badfa6249dcb55f2b399c2575946e))

## [2.42.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.41.0...bc-platform-2.42.0) (2026-12-06)


### New and changed

* **radiance:** run the W4 many-row forms as a libr2 moe_gemm_q row ([#2276](https://github.com/audiagentic/bigcherry/issues/2276)) ([b7be5d1](https://github.com/audiagentic/bigcherry/commit/b7be5d17d3050405655f7a8a881d2fdc648d5e41))

## [2.41.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.40.1...bc-platform-2.41.0) (2026-12-06)


### New and changed

* **radiance:** libr4d-bc, an override library built from upstream source (RUM32) ([#2270](https://github.com/audiagentic/bigcherry/issues/2270)) ([f0a9aab](https://github.com/audiagentic/bigcherry/commit/f0a9aab0c10ae149c94bab80d1c880fdb2e62ebe))

## [2.40.1](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.40.0...bc-platform-2.40.1) (2026-12-05)


### Fixes

* **patch:** a known-broken disposition covers only the failure it records ([#2253](https://github.com/audiagentic/bigcherry/issues/2253)) ([6e88173](https://github.com/audiagentic/bigcherry/commit/6e8817336150b8f9900204f6cd092efe91c56fb1))

## [2.40.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.39.0...bc-platform-2.40.0) (2026-12-05)


### New and changed

* **radiance:** serve on Radiance 2.5.0 ([#2246](https://github.com/audiagentic/bigcherry/issues/2246)) ([592a43f](https://github.com/audiagentic/bigcherry/commit/592a43fe447493b5123827d32f8497356ed07764))

## [2.39.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.38.0...bc-platform-2.39.0) (2026-12-05)


### New and changed

* **radiance:** expert helpers run IQ2 and IQ8R on the engine's blocks with an 8-byte route record ([#2235](https://github.com/audiagentic/bigcherry/issues/2235)) ([447360d](https://github.com/audiagentic/bigcherry/commit/447360d2c023079f675e7bea56eeea93aab0a5b1))

## [2.38.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.37.2...bc-platform-2.38.0) (2026-12-05)


### New and changed

* **radiance:** run IQ8R expert helpers on the native executor ([#2228](https://github.com/audiagentic/bigcherry/issues/2228)) ([f875df6](https://github.com/audiagentic/bigcherry/commit/f875df68b52d065ff708d5ebb3f0a8431f484365))

## [2.37.2](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.37.1...bc-platform-2.37.2) (2026-12-04)


### Fixes

* **serving:** admit fractional reserve in sealed inspector reports ([#2215](https://github.com/audiagentic/bigcherry/issues/2215)) ([d6f47b8](https://github.com/audiagentic/bigcherry/commit/d6f47b86e8943568cf8d7069e70e2f3dea70c45d))
* **serving:** drop MemFree admission floor ([#2218](https://github.com/audiagentic/bigcherry/issues/2218)) ([3f8a52c](https://github.com/audiagentic/bigcherry/commit/3f8a52c2c7ce9f2be8d7831418f8730a8d5c8759))

## [2.37.1](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.37.0...bc-platform-2.37.1) (2026-12-04)


### Fixes

* **radiance:** reapply missing Qwen4 review contracts ([#2209](https://github.com/audiagentic/bigcherry/issues/2209)) ([f9857e1](https://github.com/audiagentic/bigcherry/commit/f9857e12399c2d40fc8826d8fc4b98ae9c7d5ec9))
* **radiance:** remove the F3 sidecar wiring from the remote-MoE production path ([#2212](https://github.com/audiagentic/bigcherry/issues/2212)) ([58ac80a](https://github.com/audiagentic/bigcherry/commit/58ac80a75d4993d09ca5451c4b57df4d6c0dd3c0))

## [2.37.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.36.0...bc-platform-2.37.0) (2026-12-04)


### New and changed

* **radiance:** integrate experimental Qwen4 native INT8 qualification ([#2197](https://github.com/audiagentic/bigcherry/issues/2197)) ([25092f3](https://github.com/audiagentic/bigcherry/commit/25092f3f9e93f49c75b3b11aa81c0e219ba1db4f))


### Fixes

* **radiance:** resolve native overlay origins independently of selftest aliases ([#2203](https://github.com/audiagentic/bigcherry/issues/2203)) ([8bb79fc](https://github.com/audiagentic/bigcherry/commit/8bb79fc702bd8c0bdded7a823f47b7d79218f23b))

## [2.36.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.35.1...bc-platform-2.36.0) (2026-12-04)


### New and changed

* **radiance:** engine snapshot and publication binding for the F3 route sidecar ([#2200](https://github.com/audiagentic/bigcherry/issues/2200)) ([82e52c6](https://github.com/audiagentic/bigcherry/commit/82e52c62519effbfa40854db9acbee65fe6892c6))

## [2.35.1](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.35.0...bc-platform-2.35.1) (2026-12-04)


### Fixes

* **radiance:** bound the experimental F2s gather launch by the output view ([#2195](https://github.com/audiagentic/bigcherry/issues/2195)) ([8e9eb63](https://github.com/audiagentic/bigcherry/commit/8e9eb632bc7f64e7229aa87e406c7ffc4677bdd5))
* **radiance:** validate complete remote expert admission ([#2193](https://github.com/audiagentic/bigcherry/issues/2193)) ([bfa27a0](https://github.com/audiagentic/bigcherry/commit/bfa27a00c77e85742c230e15c4bbd293088d99f2))

## [2.35.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.34.3...bc-platform-2.35.0) (2026-12-04)


### New and changed

* **radiance:** bounded ownership and failure latch for the F3 route sidecar ([#2194](https://github.com/audiagentic/bigcherry/issues/2194)) ([ca05bd5](https://github.com/audiagentic/bigcherry/commit/ca05bd532d3bc688e89540466292fcf7faa0f9c9))
* **radiance:** expected-route sidecar for F3 route completeness, host slice ([#2189](https://github.com/audiagentic/bigcherry/issues/2189)) ([b59f43d](https://github.com/audiagentic/bigcherry/commit/b59f43d66446979c639d0895d60778bd6b1045e4))

## [2.34.3](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.34.2...bc-platform-2.34.3) (2026-12-04)


### Fixes

* **build:** honor compile caps in Radiance bump engine checks ([#2183](https://github.com/audiagentic/bigcherry/issues/2183)) ([c41128f](https://github.com/audiagentic/bigcherry/commit/c41128f5b6c42f755501d1016b559b4ec3c0720e))

## [2.34.2](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.34.1...bc-platform-2.34.2) (2026-12-04)


### Fixes

* **evidence:** count three arrays for STREAM Triad traffic ([#2179](https://github.com/audiagentic/bigcherry/issues/2179)) ([73685e6](https://github.com/audiagentic/bigcherry/commit/73685e6ebf59e49d3b925b6420b008cf49e249e3))

## [2.34.1](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.34.0...bc-platform-2.34.1) (2026-12-04)


### Fixes

* **build:** honor compile caps in runtime bundle commands ([#2176](https://github.com/audiagentic/bigcherry/issues/2176)) ([8bd8570](https://github.com/audiagentic/bigcherry/commit/8bd85704c5bd858efb170b20eba550604d9e6967))

## [2.34.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.33.0...bc-platform-2.34.0) (2026-12-03)


### New and changed

* **lab:** add opt-in H13 native fixture bridge ([#2164](https://github.com/audiagentic/bigcherry/issues/2164)) ([b46a6c6](https://github.com/audiagentic/bigcherry/commit/b46a6c6ebeb0d53abf158f2d42b083616852b376))


### Fixes

* **serving:** accept the Radiance i8 KV cache ([#2169](https://github.com/audiagentic/bigcherry/issues/2169)) ([8082854](https://github.com/audiagentic/bigcherry/commit/8082854b19afdd450811520939018839384edff2))

## [2.33.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.32.0...bc-platform-2.33.0) (2026-12-03)


### New and changed

* **lab:** validate offline cross-provider comparison mappings ([#2157](https://github.com/audiagentic/bigcherry/issues/2157)) ([dd100fc](https://github.com/audiagentic/bigcherry/commit/dd100fc842ba178b5fa544f0783ef8dde0a1a4ea))

## [2.32.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.31.1...bc-platform-2.32.0) (2026-12-03)


### New and changed

* **lab:** add a host lane quantization and reduction oracle ([#2154](https://github.com/audiagentic/bigcherry/issues/2154)) ([cab2d75](https://github.com/audiagentic/bigcherry/commit/cab2d75f3bbaa34b40209473d3a53f63510b4675))

## [2.31.1](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.31.0...bc-platform-2.31.1) (2026-12-03)


### Fixes

* **lab:** refresh native KLD reference-arm configuration ([#2152](https://github.com/audiagentic/bigcherry/issues/2152)) ([3711896](https://github.com/audiagentic/bigcherry/commit/37118962bd306b210fe2234e930212d7c5437dc5))

## [2.31.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.30.2...bc-platform-2.31.0) (2026-12-03)


### New and changed

* **lab:** add a scalar W4NL64 host reference ([#2150](https://github.com/audiagentic/bigcherry/issues/2150)) ([2b03952](https://github.com/audiagentic/bigcherry/commit/2b039525772886b024c9d30523890c735d2f6489))

## [2.30.2](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.30.1...bc-platform-2.30.2) (2026-12-03)


### Fixes

* **lab:** accept observed gfx1030 W4H2 wave32 receipts ([#2148](https://github.com/audiagentic/bigcherry/issues/2148)) ([2a078ef](https://github.com/audiagentic/bigcherry/commit/2a078eff9c103b005cc07e6053e6380de494dd80))

## [2.30.1](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.30.0...bc-platform-2.30.1) (2026-12-03)


### Fixes

* **lab:** derive replay geometry and register fixed-cell documentation ([#2143](https://github.com/audiagentic/bigcherry/issues/2143)) ([dfe0b3c](https://github.com/audiagentic/bigcherry/commit/dfe0b3c351d1970a03ccd0a6890022ae9b2b61fb))

## [2.30.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.29.0...bc-platform-2.30.0) (2026-12-03)


### New and changed

* **lab:** kbench route fixture decoder, typed manifest and checks (H04) ([#2140](https://github.com/audiagentic/bigcherry/issues/2140)) ([b1f6302](https://github.com/audiagentic/bigcherry/commit/b1f6302d21177dbefb7b586af1428581c83dd0f0))

## [2.29.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.28.0...bc-platform-2.29.0) (2026-12-03)


### New and changed

* **lab:** shared power telemetry adapter for kbench evidence (H11) ([#2138](https://github.com/audiagentic/bigcherry/issues/2138)) ([3f0843d](https://github.com/audiagentic/bigcherry/commit/3f0843d5c807df62f00af7ee7c48b0c7ccc83c28))

## [2.28.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.27.0...bc-platform-2.28.0) (2026-12-03)


### New and changed

* **lab:** kbench_ab v2 side resolver, paired blocks and fail-closed resume (H01-H03) ([#2136](https://github.com/audiagentic/bigcherry/issues/2136)) ([e0c06a1](https://github.com/audiagentic/bigcherry/commit/e0c06a1871fca08f77b11505f3cce55c5ee44342))

## [2.27.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.26.0...bc-platform-2.27.0) (2026-12-03)


### New and changed

* **lab:** kbench evidence emitter, schemas and run-budget estimator (H10) ([#2134](https://github.com/audiagentic/bigcherry/issues/2134)) ([f0cee1b](https://github.com/audiagentic/bigcherry/commit/f0cee1b3aa1540f7c97e212ecbbc5269a8e0ecae))

## [2.26.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.25.0...bc-platform-2.26.0) (2026-12-03)


### New and changed

* **radiance:** experimental stream keepalive patch rad0095 for long prefills ([#2129](https://github.com/audiagentic/bigcherry/issues/2129)) ([ebd0e07](https://github.com/audiagentic/bigcherry/commit/ebd0e07f43f46289474d03709d986350cd835e47))

## [2.25.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.24.0...bc-platform-2.25.0) (2026-12-03)


### New and changed

* **lab:** legacy lane bench DOWN, OutputLane and Quad16 contracts and launch skeletons ([#2125](https://github.com/audiagentic/bigcherry/issues/2125)) ([ca1de52](https://github.com/audiagentic/bigcherry/commit/ca1de52d70b999f723614d0a06ae0e70df99f93b))

## [2.24.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.23.0...bc-platform-2.24.0) (2026-12-03)


### New and changed

* **libr2:** W4 prefill rows host contract and boundary matrix ([#2119](https://github.com/audiagentic/bigcherry/issues/2119)) ([00889e0](https://github.com/audiagentic/bigcherry/commit/00889e04a13431332e31bad6fbe7e5d5030c35df))

## [2.23.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.22.0...bc-platform-2.23.0) (2026-12-03)


### New and changed

* **serving:** host-kv-mib expressions, system reserve, auto as 1.5x the VRAM KV cache within the free room ([#2118](https://github.com/audiagentic/bigcherry/issues/2118)) ([e192c88](https://github.com/audiagentic/bigcherry/commit/e192c8857d5ca7c3d3f615aea315be28b456ce18))

## [2.22.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.21.1...bc-platform-2.22.0) (2026-12-03)


### New and changed

* **lab:** W4 decode oracle host checker (selftest, fake, tests) ([#2116](https://github.com/audiagentic/bigcherry/issues/2116)) ([9b4647e](https://github.com/audiagentic/bigcherry/commit/9b4647e987a407fab7b0e46e1a72d833cf479c49))

## [2.21.1](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.21.0...bc-platform-2.21.1) (2026-12-03)


### Fixes

* **serving:** host-kv-mib auto sizes from host room; drop pool-plus-one threshold ([#2112](https://github.com/audiagentic/bigcherry/issues/2112)) ([12e0d74](https://github.com/audiagentic/bigcherry/commit/12e0d7416a431db9ebf4f4ef00b065855ee2f44c))

## [2.21.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.20.0...bc-platform-2.21.0) (2026-12-03)


### New and changed

* **lab:** legacy lane microbench contract and W4H2 launch skeleton (L3, H06) ([#2110](https://github.com/audiagentic/bigcherry/issues/2110)) ([f2bd75f](https://github.com/audiagentic/bigcherry/commit/f2bd75f0b6b0ce37aa2a1be451dd004e11ca2c90))

## [2.20.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.19.0...bc-platform-2.20.0) (2026-12-02)


### New and changed

* **patch:** rad0094 experimental native IQ8R quantised routed-expert host test (F1C cell 1) ([#2104](https://github.com/audiagentic/bigcherry/issues/2104)) ([ba63cfe](https://github.com/audiagentic/bigcherry/commit/ba63cfe773742bc689fadc795160195465b70f12))

## [2.19.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.18.0...bc-platform-2.19.0) (2026-12-02)


### New and changed

* **patch:** rad0093 experimental device spike test that preserves the M=129 regression ([#2098](https://github.com/audiagentic/bigcherry/issues/2098)) ([f9ca1f1](https://github.com/audiagentic/bigcherry/commit/f9ca1f174c0c2c55c92956f1ae570a7b4d95bb7b))

## [2.18.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.17.0...bc-platform-2.18.0) (2026-12-02)


### New and changed

* **lab:** ggml-row-check, the correctness gate for the gfx11 ggml rows ([#2085](https://github.com/audiagentic/bigcherry/issues/2085)) ([000472a](https://github.com/audiagentic/bigcherry/commit/000472ad33459fe73feb525743f7b2d7ac88c679))

## [2.17.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.16.0...bc-platform-2.17.0) (2026-12-02)


### New and changed

* **patch:** rad0092 experimental selected-load seam for the native loader (RUM14 F2) ([#2079](https://github.com/audiagentic/bigcherry/issues/2079)) ([d7b57d9](https://github.com/audiagentic/bigcherry/commit/d7b57d9ce62e1fdd91d941b099a8650edd09bd5b))

## [2.16.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.15.1...bc-platform-2.16.0) (2026-12-02)


### New and changed

* **patch:** rad0091 experimental native BF16 routed-expert host test for RUM19 F1 ([#2075](https://github.com/audiagentic/bigcherry/issues/2075)) ([6afa270](https://github.com/audiagentic/bigcherry/commit/6afa270cac158b0c01cbacc7cd0bf08339d666ca))

## [2.15.1](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.15.0...bc-platform-2.15.1) (2026-12-02)


### Fixes

* **power:** the R9700 efficient setting applies no voltage offset ([#2071](https://github.com/audiagentic/bigcherry/issues/2071)) ([fa62ee7](https://github.com/audiagentic/bigcherry/commit/fa62ee76ac47e8b796a151e3794df9075c7417a7))

## [2.15.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.14.0...bc-platform-2.15.0) (2026-12-02)


### New and changed

* **radiance:** the measured Qwen3.8-27B configs turn the host RAM KV tier on (auto, overlap) with early publication ([#2064](https://github.com/audiagentic/bigcherry/issues/2064)) ([ecc81ec](https://github.com/audiagentic/bigcherry/commit/ecc81ec4f28eee378eba2adbefe6ef1b94ccf512))

## [2.14.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.13.0...bc-platform-2.14.0) (2026-12-02)


### New and changed

* **patch:** promote rad0083_prefix_early_publish ([#2059](https://github.com/audiagentic/bigcherry/issues/2059)) ([b4178bd](https://github.com/audiagentic/bigcherry/commit/b4178bd9a96598c02f646283cd027d446b65099c))

## [2.13.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.12.0...bc-platform-2.13.0) (2026-12-02)


### New and changed

* **patch:** promote rad0076_tier_kernels_per_rank, rad0078_sessions_fresh, rad0079_tier_rebind_lost, rad0080_tier_host_tokens, rad0081_tier_verify, rad0082_kv_cache_method ([#2055](https://github.com/audiagentic/bigcherry/issues/2055)) ([d594dfd](https://github.com/audiagentic/bigcherry/commit/d594dfdd4cb4d5aee40abde577d78714381c1c87))

## [2.12.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.11.2...bc-platform-2.12.0) (2026-12-01)


### New and changed

* **serving:** capture the recorder snapshot before the engine stops (MRC09 S2) ([#2028](https://github.com/audiagentic/bigcherry/issues/2028)) ([f13cb55](https://github.com/audiagentic/bigcherry/commit/f13cb55c5a84c00f7974d3e732bbcab9d6653192))

## [2.11.2](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.11.1...bc-platform-2.11.2) (2026-12-01)


### Fixes

* **serving:** judge a heat file's date against the time it was read, not the time the check began ([#2022](https://github.com/audiagentic/bigcherry/issues/2022)) ([bc91f6e](https://github.com/audiagentic/bigcherry/commit/bc91f6eeb87ee5db3c9cec839a0c23070032a801))

## [2.11.1](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.11.0...bc-platform-2.11.1) (2026-12-01)


### Fixes

* **radiance:** overlap gives up a surplus host copy only for a copy the front needs ([#2015](https://github.com/audiagentic/bigcherry/issues/2015)) ([e8b50da](https://github.com/audiagentic/bigcherry/commit/e8b50da5dcfdf68694d3cabdb3d2d39dc7d7f1bb))

## [2.11.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.10.0...bc-platform-2.11.0) (2026-12-01)


### New and changed

* **radiance:** keep the drafter window in checkpoint slots on the 27B configs ([#2009](https://github.com/audiagentic/bigcherry/issues/2009)) ([c83ee60](https://github.com/audiagentic/bigcherry/commit/c83ee60672da484b07d28109d0bc776b971fbeef))

## [2.10.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.9.0...bc-platform-2.10.0) (2026-12-01)


### New and changed

* **tools:** recorder snapshot contract, generic validation and projection (MRC09 S0) ([#2007](https://github.com/audiagentic/bigcherry/issues/2007)) ([e3d4fd1](https://github.com/audiagentic/bigcherry/commit/e3d4fd160eaaa51f11ef593849d882e6ade40ee3))

## [2.9.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.8.1...bc-platform-2.9.0) (2026-11-30)


### New and changed

* **serving:** host KV tier plan record, opt-in auto sizing and restore verify setting (RSC26) ([03d3d0e](https://github.com/audiagentic/bigcherry/commit/03d3d0e7ff6cd48a2bfe437995c7351c5c0e7eb9))

## [2.8.1](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.8.0...bc-platform-2.8.1) (2026-11-30)


### Fixes

* **release:** pin-bump pins the commit for engines that state their version beside the pin ([66fa690](https://github.com/audiagentic/bigcherry/commit/66fa690ec4f72472ddf011e61ac48decf52dfc4d))
* **release:** the pinned version's tag names a commit-pinned engine's pin ([03519ad](https://github.com/audiagentic/bigcherry/commit/03519ada7626a5a8f782239ce951f1fc78ee68c0))

## [2.8.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.7.0...bc-platform-2.8.0) (2026-11-30)


### New and changed

* **serving:** bc-serve init writes an editable config for this host's cards from the shipped configs ([#1984](https://github.com/audiagentic/bigcherry/issues/1984)) ([b4e8580](https://github.com/audiagentic/bigcherry/commit/b4e858010a80f5952a211635b7529a7362069260))

## [2.7.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.6.0...bc-platform-2.7.0) (2026-11-30)


### New and changed

* **radiance:** rad0081 kv-tier-verify checks host-tier entries before a restore ([#1973](https://github.com/audiagentic/bigcherry/issues/1973)) ([f2a4ecd](https://github.com/audiagentic/bigcherry/commit/f2a4ecddfaa7eb7e83beb786fbe58c36989f1990))

## [2.6.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.5.0...bc-platform-2.6.0) (2026-11-30)


### New and changed

* **serving:** per-card power settings are a devices section of power-profiles.yaml; power-site.yaml goes ([#1966](https://github.com/audiagentic/bigcherry/issues/1966)) ([e977ee7](https://github.com/audiagentic/bigcherry/commit/e977ee7ffca390e00dd673f5d46bdbea0ef638bb))

## [2.5.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.4.0...bc-platform-2.5.0) (2026-11-30)


### New and changed

* **serving:** read helper settings from the release's data/helper_profile.yaml at run time ([#1964](https://github.com/audiagentic/bigcherry/issues/1964)) ([1727516](https://github.com/audiagentic/bigcherry/commit/172751673a6d5c0e49ebd0b20aae3037a6a05bd8))


### Fixes

* **radiance:** efficient caps the XTX at 2500 MHz, from a 27B power matrix ([#1960](https://github.com/audiagentic/bigcherry/issues/1960)) ([111daf0](https://github.com/audiagentic/bigcherry/commit/111daf024f2141b56aa2b506c97f4cdd9c8b7d02))

## [2.4.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.3.1...bc-platform-2.4.0) (2026-11-30)


### New and changed

* **serving:** drop power qualification receipts (PWR18) ([#1955](https://github.com/audiagentic/bigcherry/issues/1955)) ([16d50b0](https://github.com/audiagentic/bigcherry/commit/16d50b074b02529e8d5f6e9ff03608656e5f0f77))


### Fixes

* **lab:** regenerate the native lab arms after the shipped config changes ([#1956](https://github.com/audiagentic/bigcherry/issues/1956)) ([c10ae86](https://github.com/audiagentic/bigcherry/commit/c10ae86c063642fec66a7838440ab46695eabd54))

## [2.3.1](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.3.0...bc-platform-2.3.1) (2026-11-30)


### Fixes

* **radiance:** the R9700 efficient setting is -100 mV; evidence of the -125 mV hang; plan PWR18 ([#1953](https://github.com/audiagentic/bigcherry/issues/1953)) ([c869aa3](https://github.com/audiagentic/bigcherry/commit/c869aa37183eb46c5e3406d5ab68ba4996ae61dc))
* **serving:** route the power settle wait through the sealed backend interface ([#1948](https://github.com/audiagentic/bigcherry/issues/1948)) ([27458c1](https://github.com/audiagentic/bigcherry/commit/27458c1c5df0de2e40b171a48c1e2c2605d74457))

## [2.3.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.2.0...bc-platform-2.3.0) (2026-11-30)


### New and changed

* **bench:** optional board watt sampling for any workload run ([#1947](https://github.com/audiagentic/bigcherry/issues/1947)) ([2795074](https://github.com/audiagentic/bigcherry/commit/27950749bc65a7a2783ae63e6b62ac689b220528))

## [2.2.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.1.1...bc-platform-2.2.0) (2026-11-30)


### New and changed

* **serving:** calibration seeds read at run time from the release's data/calibration.yaml ([#1932](https://github.com/audiagentic/bigcherry/issues/1932)) ([715b667](https://github.com/audiagentic/bigcherry/commit/715b66728a8739c2555178a9466311883b51b0ac))

## [2.1.1](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.1.0...bc-platform-2.1.1) (2026-11-30)


### Fixes

* **serving:** an unresolved power journal does not block a start that writes nothing ([#1927](https://github.com/audiagentic/bigcherry/issues/1927)) ([2c3a12a](https://github.com/audiagentic/bigcherry/commit/2c3a12ad9c81c7077654a8583ef62c4f55464c5f))
* **serving:** wait for a faulted card's controls to read back before refusing a power restore ([#1935](https://github.com/audiagentic/bigcherry/issues/1935)) ([315c8c6](https://github.com/audiagentic/bigcherry/commit/315c8c6eb635a4c818e04582371fcb5a531f8705))

## [2.1.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.0.1...bc-platform-2.1.0) (2026-11-30)


### New and changed

* **serving:** read card types from a shipped YAML file at run time ([#1905](https://github.com/audiagentic/bigcherry/issues/1905)) ([38ee526](https://github.com/audiagentic/bigcherry/commit/38ee5263f104ae9c9e7481edce26bf72a805a8ec))

## [2.0.1](https://github.com/audiagentic/bigcherry/compare/bc-platform-2.0.0...bc-platform-2.0.1) (2026-11-30)


### Fixes

* **radiance:** accept the published 2031 line until the pin reaches it; drop the duplicate changelog entry ([#1919](https://github.com/audiagentic/bigcherry/issues/1919)) ([e5950dc](https://github.com/audiagentic/bigcherry/commit/e5950dc25ec67b5379078a388ecab9e651ba485c))
* **radiance:** the release manifest follows the pinned Radiance version again ([#1914](https://github.com/audiagentic/bigcherry/issues/1914)) ([a628483](https://github.com/audiagentic/bigcherry/commit/a6284831ef6a39263ba576b8f3b2bc0cbab4be09))

## [2.0.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.94.4...bc-platform-2.0.0) (2026-11-30)


### ⚠ BREAKING CHANGES

* **serving:** external power profiles with a default, no platform lease in bc-serve ([#1896](https://github.com/audiagentic/bigcherry/issues/1896))

### New and changed

* **serving:** external power profiles with a default, no platform lease in bc-serve ([#1896](https://github.com/audiagentic/bigcherry/issues/1896)) ([58285c6](https://github.com/audiagentic/bigcherry/commit/58285c6c951cf25c8663e78d43daf81fd79c0917))

## [1.94.4](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.94.3...bc-platform-1.94.4) (2026-11-29)


### Fixes

* **radiance:** refuse a zero original board cap in the power preflight ([#1889](https://github.com/audiagentic/bigcherry/issues/1889)) ([0a0bef6](https://github.com/audiagentic/bigcherry/commit/0a0bef6c048296690be6393a224f2aa827a652cb))

## [1.94.3](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.94.2...bc-platform-1.94.3) (2026-11-29)


### Fixes

* **radiance:** key stored startup measurements by what shapes them and measure again in the same start ([#1883](https://github.com/audiagentic/bigcherry/issues/1883)) ([1e02ba7](https://github.com/audiagentic/bigcherry/commit/1e02ba7d277a104d34164fa23251806931933a16))

## [1.94.2](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.94.1...bc-platform-1.94.2) (2026-11-29)


### Fixes

* **radiance:** find the live-placement calibration by model and cards only ([#1877](https://github.com/audiagentic/bigcherry/issues/1877)) ([fe4bce7](https://github.com/audiagentic/bigcherry/commit/fe4bce7ce57de7ebaf4bd20559706d54fd7bc13e))
* **radiance:** keep a power qualification across kernel and driver upgrades ([#1878](https://github.com/audiagentic/bigcherry/issues/1878)) ([6c06180](https://github.com/audiagentic/bigcherry/commit/6c061807fe2c297fce1332be03436648177ecd2e))

## [1.94.1](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.94.0...bc-platform-1.94.1) (2026-11-29)


### Fixes

* **lab:** keep a copied config's bundle heat seed resolvable; record Gate E on 2030.12.0 ([#1863](https://github.com/audiagentic/bigcherry/issues/1863)) ([9646dd9](https://github.com/audiagentic/bigcherry/commit/9646dd9c9678e4514ecd274028078e0d897bc331))

## [1.94.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.93.1...bc-platform-1.94.0) (2026-11-29)


### New and changed

* **radiance:** efficient power profile applies by default at model start ([#1768](https://github.com/audiagentic/bigcherry/issues/1768)) ([babd51a](https://github.com/audiagentic/bigcherry/commit/babd51aa0f4456247f51f102d13ba7b7ec681017))

## [1.93.1](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.93.0...bc-platform-1.93.1) (2026-11-29)


### Fixes

* **serving:** read helper logs incrementally and check native config variants ([#1839](https://github.com/audiagentic/bigcherry/issues/1839)) ([710fb63](https://github.com/audiagentic/bigcherry/commit/710fb63f3a16e1c7a013e575d8fbe93a5fa7bc7a))

## [1.93.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.92.0...bc-platform-1.93.0) (2026-11-29)


### New and changed

* **radiance:** bc-serve's KV cache fallback is the bf16_i8 standard ([#1836](https://github.com/audiagentic/bigcherry/issues/1836)) ([e0eef55](https://github.com/audiagentic/bigcherry/commit/e0eef55454fa9d18f305fbb9960f803543cf7d77))
* **radiance:** bf16_i8 is the standard KV cache for the Qwen3.8-27B configs ([#1835](https://github.com/audiagentic/bigcherry/issues/1835)) ([cda7813](https://github.com/audiagentic/bigcherry/commit/cda7813cf93c0a9d6d438944d5ed5f56e9d7c031))

## [1.92.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.91.0...bc-platform-1.92.0) (2026-11-29)


### New and changed

* **patch:** promote rad0073_growth_error_status ([#1829](https://github.com/audiagentic/bigcherry/issues/1829)) ([a9df697](https://github.com/audiagentic/bigcherry/commit/a9df697943726008c336a6aeeab8819f3576bbea))

## [1.91.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.90.2...bc-platform-1.91.0) (2026-11-28)


### New and changed

* **patch:** promote rad0074_session_beyond_pool ([#1822](https://github.com/audiagentic/bigcherry/issues/1822)) ([5b63454](https://github.com/audiagentic/bigcherry/commit/5b63454585fb32e0329030d3ee732a49c3f292cf))

## [1.90.2](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.90.1...bc-platform-1.90.2) (2026-11-28)


### Fixes

* **rsc17:** start with a --max-model-len larger than the KV cache and report its capacity ([#1817](https://github.com/audiagentic/bigcherry/issues/1817)) ([ac44cca](https://github.com/audiagentic/bigcherry/commit/ac44cca3a99c092965dbde520a7fe871e215df9e))

## [1.90.1](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.90.0...bc-platform-1.90.1) (2026-11-28)


### Fixes

* **radiance:** count queue scratch and prefetch in each rank's memory ledger (RSC17) ([#1808](https://github.com/audiagentic/bigcherry/issues/1808)) ([47185b2](https://github.com/audiagentic/bigcherry/commit/47185b250a088fe04675ddbf7949821ea1c455fe))

## [1.90.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.89.0...bc-platform-1.90.0) (2026-11-28)


### New and changed

* **radiance:** qwen27b-tp3-long-q4bc config for the three-rank IQ4R-L V4 container ([#1801](https://github.com/audiagentic/bigcherry/issues/1801)) ([a9984d6](https://github.com/audiagentic/bigcherry/commit/a9984d6f514720f22422645075a710748ffbfbd1))


### Performance

* **bc-iqr:** the vocabulary head skips blocks of padding rows ([#1797](https://github.com/audiagentic/bigcherry/issues/1797)) ([210fddb](https://github.com/audiagentic/bigcherry/commit/210fddb3d12e5ec7bc682e7081c253636de6b24a))

## [1.89.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.88.1...bc-platform-1.89.0) (2026-11-28)


### New and changed

* **radiance:** qwen27b-tp3-long-q6 config for the upstream IQ6R-L V4 container ([#1796](https://github.com/audiagentic/bigcherry/issues/1796)) ([da5a420](https://github.com/audiagentic/bigcherry/commit/da5a420463533badd0786c5bd2f13a8d06a83b54))

## [1.88.1](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.88.0...bc-platform-1.88.1) (2026-11-28)


### Fixes

* **release:** a config rename no longer blocks upgrading an installed release ([#1792](https://github.com/audiagentic/bigcherry/issues/1792)) ([a1e8c49](https://github.com/audiagentic/bigcherry/commit/a1e8c499718b0c0a4856fa769279c1991aec3d58))

## [1.88.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.87.2...bc-platform-1.88.0) (2026-11-28)


### New and changed

* **radiance:** name the weight width in the Qwen 27B TP3 config names ([#1787](https://github.com/audiagentic/bigcherry/issues/1787)) ([0cf55e3](https://github.com/audiagentic/bigcherry/commit/0cf55e3ffe3c9a9e87b6dd04c9eab42a6a05d50c))

## [1.87.2](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.87.1...bc-platform-1.87.2) (2026-11-28)


### Fixes

* **radiance:** bc-iqr's 6-bit gated tile runs the native gfx1100 path ([#1780](https://github.com/audiagentic/bigcherry/issues/1780)) ([a60d0fb](https://github.com/audiagentic/bigcherry/commit/a60d0fb7c2c45f7f00ed46054298c0164ed6d9d6))

## [1.87.1](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.87.0...bc-platform-1.87.1) (2026-11-28)


### Fixes

* **lab:** Flash-Next parity sess8 covariate counts mixed steps on 2.3 ([#1773](https://github.com/audiagentic/bigcherry/issues/1773)) ([1b4b421](https://github.com/audiagentic/bigcherry/commit/1b4b4211262f8d4aee56a13caa611ead49f3fdcc))

## [1.87.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.86.0...bc-platform-1.87.0) (2026-11-28)


### New and changed

* **radiance:** IQR-V4 TP3 long config with a bf16-key, int8-value cache ([#1767](https://github.com/audiagentic/bigcherry/issues/1767)) ([20421c6](https://github.com/audiagentic/bigcherry/commit/20421c673975f4976988595b2aef3403de1fecdd))

## [1.86.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.85.0...bc-platform-1.86.0) (2026-11-28)


### New and changed

* **unit-harness:** scope changed paths by compiler dependency records (--deps-build) ([#1761](https://github.com/audiagentic/bigcherry/issues/1761)) ([f09a6be](https://github.com/audiagentic/bigcherry/commit/f09a6be4aa4bb9f405638d6e043ae94a66cbba01))

## [1.85.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.84.1...bc-platform-1.85.0) (2026-11-28)


### New and changed

* **unit-harness:** Flash-Next expert GEMM family (moe_gemm_w4a8i8) ([#1760](https://github.com/audiagentic/bigcherry/issues/1760)) ([32bfa64](https://github.com/audiagentic/bigcherry/commit/32bfa64cce8341bda1b89e4dfee046bdeb008f44))
* **unit-harness:** int8 trunk family for Flash-Next's engine rows ([#1757](https://github.com/audiagentic/bigcherry/issues/1757)) ([c7de26e](https://github.com/audiagentic/bigcherry/commit/c7de26e924fe144fe135fce6a27cf6d86f8bc29e))

## [1.84.1](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.84.0...bc-platform-1.84.1) (2026-11-28)


### Fixes

* **release:** pin-release no longer builds or uploads a runtime bundle; the bundle is CI's ([#1755](https://github.com/audiagentic/bigcherry/issues/1755)) ([ccde261](https://github.com/audiagentic/bigcherry/commit/ccde261e12a32bbeb2346f869867ae4306a08aba))

## [1.84.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.83.0...bc-platform-1.84.0) (2026-11-28)


### New and changed

* **unit-harness:** int8 vocabulary head family; families name every row their case checks ([#1751](https://github.com/audiagentic/bigcherry/issues/1751)) ([ba0da4d](https://github.com/audiagentic/bigcherry/commit/ba0da4dee61c6a87606885fe102d747ffa496d4a))


### Performance

* **radiance:** qwen27b TP2 and TP3 batch 4096, TP2 pipelined prefill (VTP59) ([#1747](https://github.com/audiagentic/bigcherry/issues/1747)) ([fef265b](https://github.com/audiagentic/bigcherry/commit/fef265bec534c9d1a5c2e82ed77adef84814da83))

## [1.83.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.82.2...bc-platform-1.83.0) (2026-11-28)


### New and changed

* **unit-harness:** IQ8R trunk family on the 2.3.0 pin; replay only changed kernel code ([#1743](https://github.com/audiagentic/bigcherry/issues/1743)) ([04cffc8](https://github.com/audiagentic/bigcherry/commit/04cffc8681dd1e6f3600e8a2cddef72a790473a5))

## [1.82.2](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.82.1...bc-platform-1.82.2) (2026-11-28)


### Fixes

* **release:** pin-release finds the record of a hash pin through its tag ([af692d7](https://github.com/audiagentic/bigcherry/commit/af692d7341e6692e3180f12c5b530dfb711b94bb))

## [1.82.1](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.82.0...bc-platform-1.82.1) (2026-11-27)


### Fixes

* **release:** reconcile manifests for every release component ([#1724](https://github.com/audiagentic/bigcherry/issues/1724)) ([437799b](https://github.com/audiagentic/bigcherry/commit/437799b4ef3dc0c0d60dfa7f183e8b96488f2b56))

## [1.82.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.81.1...bc-platform-1.82.0) (2026-11-27)


### New and changed

* **labs:** land IQ6R-V4 converter toolchain, rad0062 patch and lane evidence ([#1718](https://github.com/audiagentic/bigcherry/issues/1718)) ([f818ec5](https://github.com/audiagentic/bigcherry/commit/f818ec5dac6db40eb5d3d7f23be1025d43409d93))


### Fixes

* **power:** fence same-lease power owners and align qualification captures ([#1704](https://github.com/audiagentic/bigcherry/issues/1704)) ([c7c1edb](https://github.com/audiagentic/bigcherry/commit/c7c1edbd5d84b6da0a18a979ce94397b367fd210))
* **power:** freeze stock and efficient profile intent ([#1707](https://github.com/audiagentic/bigcherry/issues/1707)) ([404a586](https://github.com/audiagentic/bigcherry/commit/404a586749f12c722906a05c236fa4a515da0b4f))
* **power:** harden native recovery and reciprocal journal admission ([#1701](https://github.com/audiagentic/bigcherry/issues/1701)) ([2b283d8](https://github.com/audiagentic/bigcherry/commit/2b283d8655a477a52165689737f3cc57ca297364))
* **radiance:** select efficient power intent for shipped models ([#1708](https://github.com/audiagentic/bigcherry/issues/1708)) ([677dc54](https://github.com/audiagentic/bigcherry/commit/677dc54a67d2b92bac3e245541dbb3d7cbd67762))
* **release:** automatically queue eligible release PRs ([#1715](https://github.com/audiagentic/bigcherry/issues/1715)) ([e997db4](https://github.com/audiagentic/bigcherry/commit/e997db4178f118d69964e8cd40e6513710e4248c))

## [1.81.1](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.81.0...bc-platform-1.81.1) (2026-11-26)


### Fixes

* **power:** implement reversible RDNA4 shader offsets in both owners ([#1685](https://github.com/audiagentic/bigcherry/issues/1685)) ([4eabbd6](https://github.com/audiagentic/bigcherry/commit/4eabbd6c784a14df10e4433388d8dff6f199cad2))

## [1.81.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.80.0...bc-platform-1.81.0) (2026-11-26)


### New and changed

* **platform:** add progressive slim GPU qualification ([#1674](https://github.com/audiagentic/bigcherry/issues/1674)) ([de907ef](https://github.com/audiagentic/bigcherry/commit/de907ef84ec9cb1906d62441e9709f924c9ed796))
* **radiance:** bind native qualification scope and physical evidence ([#1670](https://github.com/audiagentic/bigcherry/issues/1670)) ([2b75a81](https://github.com/audiagentic/bigcherry/commit/2b75a81cedd11beb8e99e1f11456d0b4ec5ca035))
* **radiance:** resolve kernel qualification from build groups ([#1644](https://github.com/audiagentic/bigcherry/issues/1644)) ([f29a806](https://github.com/audiagentic/bigcherry/commit/f29a806e86c646b88bdf3fb14ca804399e097908))


### Fixes

* **platform:** admit supervised matched resident pressure research ([#1681](https://github.com/audiagentic/bigcherry/issues/1681)) ([ca4ad08](https://github.com/audiagentic/bigcherry/commit/ca4ad0857f2e838e3e728dbdca89da2f116a83cf))
* **platform:** fence GPU power writes and verify complete restoration ([#1676](https://github.com/audiagentic/bigcherry/issues/1676)) ([147716b](https://github.com/audiagentic/bigcherry/commit/147716ba49dcf64726bf1490389eb44dbcefb496))
* **platform:** qualify gfx1030 hot workload geometry ([#1677](https://github.com/audiagentic/bigcherry/issues/1677)) ([1548533](https://github.com/audiagentic/bigcherry/commit/154853397aedad7c4dd61d12a910bce702df4f76))
* **platform:** remove sustained temperature floor and record XTX pressure tests ([#1680](https://github.com/audiagentic/bigcherry/issues/1680)) ([9aa04bf](https://github.com/audiagentic/bigcherry/commit/9aa04bfe1a7877e552300c79115f8d9a13c1330f))
* **platform:** scope RDNA3 precision exceptions to exact references ([#1665](https://github.com/audiagentic/bigcherry/issues/1665)) ([751183e](https://github.com/audiagentic/bigcherry/commit/751183e9b911641fb3c5f9cf2fe9a4253da90fac))
* **rsc14:** a plan mismatch the host cannot hold is a room refusal (exit 4), not drift ([#1668](https://github.com/audiagentic/bigcherry/issues/1668)) ([6b53745](https://github.com/audiagentic/bigcherry/commit/6b53745fcc0ff834ef3fa31c270234d01eba81d7))

## [1.80.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.79.0...bc-platform-1.80.0) (2026-11-26)


### New and changed

* **platform:** qualify explicit GPU peer pairs ([#1662](https://github.com/audiagentic/bigcherry/issues/1662)) ([79416c3](https://github.com/audiagentic/bigcherry/commit/79416c398b4132aaf0d4f82c7c7471aa285ec10a))
* **platform:** retain GPU workload telemetry and fault coverage ([#1657](https://github.com/audiagentic/bigcherry/issues/1657)) ([6975599](https://github.com/audiagentic/bigcherry/commit/697559925630547611804f972264fdb72c056f15))


### Fixes

* **lab:** a failed Gate E run keeps its logs ([#1659](https://github.com/audiagentic/bigcherry/issues/1659)) ([bd73bb6](https://github.com/audiagentic/bigcherry/commit/bd73bb6fdd275f704f2c0e0babb9a2802ab14250))

## [1.79.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.78.0...bc-platform-1.79.0) (2026-11-26)


### New and changed

* **platform:** add managed GPU qualification recipes ([#1655](https://github.com/audiagentic/bigcherry/issues/1655)) ([9f159e5](https://github.com/audiagentic/bigcherry/commit/9f159e58714776302d3b1b626c3072ac9a490ba7))
* **platform:** verify direct GPU integer wave and LDS instructions ([#1647](https://github.com/audiagentic/bigcherry/issues/1647)) ([9706830](https://github.com/audiagentic/bigcherry/commit/97068304b414b661319667bee609f05f0ad16659))
* **platform:** verify native vector dot and tensor instructions ([#1653](https://github.com/audiagentic/bigcherry/issues/1653)) ([c0702e4](https://github.com/audiagentic/bigcherry/commit/c0702e4a6f4010c4e946cc3c3ad07f358f7e2404))
* **platform:** verify rectangular GPU matrix layouts and padding ([#1650](https://github.com/audiagentic/bigcherry/issues/1650)) ([8eb2e9f](https://github.com/audiagentic/bigcherry/commit/8eb2e9fc3d4522371fa1dcb5f7367f526cb9b549))
* **rsc02:** archive rad0009, delete the manifest entry, engine entry owned by rad0070 (B2) ([#1652](https://github.com/audiagentic/bigcherry/issues/1652)) ([0480e91](https://github.com/audiagentic/bigcherry/commit/0480e9144ed9afcaae1a35e9737a81cb3e577f1a))
* **rsc02:** owner starts every engine on --config and a sealed admission (B) ([#1639](https://github.com/audiagentic/bigcherry/issues/1639)) ([38e0572](https://github.com/audiagentic/bigcherry/commit/38e05727400a4e9f6a7c09399b5d10147adb340a))


### Fixes

* **platform:** verify mixed GPU resident memory and compute ([#1651](https://github.com/audiagentic/bigcherry/issues/1651)) ([ee4fb05](https://github.com/audiagentic/bigcherry/commit/ee4fb0514a931a354ca6a5c7a5d686934bb7c68f))

## [1.78.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.77.0...bc-platform-1.78.0) (2026-11-26)


### New and changed

* **platform:** rotate exact GPU probe corpora and verify coverage ([#1645](https://github.com/audiagentic/bigcherry/issues/1645)) ([8f78ff2](https://github.com/audiagentic/bigcherry/commit/8f78ff2813cbe8d8163c90b8e8da07576a0b98a1))

## [1.77.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.76.0...bc-platform-1.77.0) (2026-11-26)


### New and changed

* **rsc02:** managed native entry patch rad0070 and engine admission document (A) ([#1635](https://github.com/audiagentic/bigcherry/issues/1635)) ([2570ff8](https://github.com/audiagentic/bigcherry/commit/2570ff8c17ab76fec3d40a16464c615f08c5c4aa))

## [1.76.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.75.0...bc-platform-1.76.0) (2026-11-25)


### New and changed

* **platform:** complete independent AI power-screen workflow ([#1629](https://github.com/audiagentic/bigcherry/issues/1629)) ([1c11499](https://github.com/audiagentic/bigcherry/commit/1c11499d08b9e75ceab7b2e068f486edd754ba5f))
* **platform:** screen observed GPU profiles under checked batched load ([#1636](https://github.com/audiagentic/bigcherry/issues/1636)) ([980babb](https://github.com/audiagentic/bigcherry/commit/980babbb190aaa8785e780d472653dbf606375a0))
* **pwr08:** typed S10 plan to power admission, effective settings in calibration key ([#1632](https://github.com/audiagentic/bigcherry/issues/1632)) ([453bdae](https://github.com/audiagentic/bigcherry/commit/453bdae50c05bcd8e5e0d03827e338cb970fed83))


### Fixes

* **platform:** use managed run records for GPU AI screening ([#1634](https://github.com/audiagentic/bigcherry/issues/1634)) ([8c22c8e](https://github.com/audiagentic/bigcherry/commit/8c22c8eab7837ce2f8f38845581c074f0b066cda))

## [1.75.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.74.0...bc-platform-1.75.0) (2026-11-25)


### New and changed

* **platform:** add independent AI power profile screen ([#1627](https://github.com/audiagentic/bigcherry/issues/1627)) ([ca5f35a](https://github.com/audiagentic/bigcherry/commit/ca5f35ad9b18687a4f6886765bd1a51710ef8bdf))

## [1.74.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.73.0...bc-platform-1.74.0) (2026-11-25)


### New and changed

* **serving:** x-bigcherry.power.profile selects a profile of one power-profiles.yaml; --power-profile is removed ([#1622](https://github.com/audiagentic/bigcherry/issues/1622)) ([ef36976](https://github.com/audiagentic/bigcherry/commit/ef369769d6ff160421246fed18605d9b091976e4))

## [1.73.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.72.0...bc-platform-1.73.0) (2026-11-25)


### New and changed

* **release:** the pin-bump drift phase stops on owned-unit origins that are blocked or changed upstream ([#1606](https://github.com/audiagentic/bigcherry/issues/1606)) ([d9a3014](https://github.com/audiagentic/bigcherry/commit/d9a30141d2d91c484f23d7739aae0bf414178260))

## [1.72.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.71.0...bc-platform-1.72.0) (2026-11-25)


### New and changed

* **radiance:** the IQR GEMM family as the third owned unit in bc-iqr; rad0065 retired ([#1603](https://github.com/audiagentic/bigcherry/issues/1603)) ([358336f](https://github.com/audiagentic/bigcherry/commit/358336fae467bec0e15ef271b7c9c473a47f5bd0))

## [1.71.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.70.1...bc-platform-1.71.0) (2026-11-25)


### New and changed

* **radiance:** bc-iqr overlay plugin with the embedding gather; pin-triage origin drift ([#1596](https://github.com/audiagentic/bigcherry/issues/1596)) ([ddfe31e](https://github.com/audiagentic/bigcherry/commit/ddfe31e6a106ac2deb8bf618921e9eb832927cb1))
* **radiance:** the vocabulary head as the second owned IQR unit in bc-iqr ([#1599](https://github.com/audiagentic/bigcherry/issues/1599)) ([10f6fea](https://github.com/audiagentic/bigcherry/commit/10f6fea6b1db0db0f9932bc62d33f08c687c104c))

## [1.70.1](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.70.0...bc-platform-1.70.1) (2026-11-25)


### Fixes

* **build:** track generated inputs and guard release artifacts ([#1574](https://github.com/audiagentic/bigcherry/issues/1574)) ([cf10a24](https://github.com/audiagentic/bigcherry/commit/cf10a24158f7f536ed5d84ca498a246f0c1bf947))

## [1.70.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.69.7...bc-platform-1.70.0) (2026-11-25)


### New and changed

* **lab:** gate-e.sh, the Gate E runner for a published radiance release ([#1525](https://github.com/audiagentic/bigcherry/issues/1525)) ([663ed52](https://github.com/audiagentic/bigcherry/commit/663ed5240dbb6ed096532829f03d8afee545c22c))
* **lab:** unit harness (RCS25): build one unit family, check resources, hashes and replay against the shipped library ([#1565](https://github.com/audiagentic/bigcherry/issues/1565)) ([24afc89](https://github.com/audiagentic/bigcherry/commit/24afc89ff30e54e2df3a4b271080ec59d08b6a6d))
* **patch:** kernel unit ownership in patch metadata, a shared-unit record, and a naming lint (RCS19) ([#1580](https://github.com/audiagentic/bigcherry/issues/1580)) ([04a043e](https://github.com/audiagentic/bigcherry/commit/04a043e415b23b87190e0d8c9025824125ff0951))
* **patch:** patch-compose-check, the composition gates: native rewrite drift and a syntax or full compile of the touched units on gfx1100 and gfx1201 ([#1552](https://github.com/audiagentic/bigcherry/issues/1552)) ([c41676c](https://github.com/audiagentic/bigcherry/commit/c41676c90bf7e7d7682f1adb561e836d2feb3f89))
* **patch:** promote rad0064_owned_weighted_head ([#1508](https://github.com/audiagentic/bigcherry/issues/1508)) ([abedaf2](https://github.com/audiagentic/bigcherry/commit/abedaf26550257ad04b7b01c38490d0421421850))
* **patch:** promote rad0065_iqr_fused_gfx1201 ([#1554](https://github.com/audiagentic/bigcherry/issues/1554)) ([8a3950b](https://github.com/audiagentic/bigcherry/commit/8a3950bdac4e89bbda4198209a6ce3bacdc386ca))
* **radiance:** cut the vocabulary head for any rank count (rad0063, untested package) ([#1497](https://github.com/audiagentic/bigcherry/issues/1497)) ([37da96c](https://github.com/audiagentic/bigcherry/commit/37da96c46395c892a17d62a51383b396b8256e65))
* **radiance:** selectable IQR-V4 (6-bit) model configs for three cards and the long layout ([#1509](https://github.com/audiagentic/bigcherry/issues/1509)) ([771d897](https://github.com/audiagentic/bigcherry/commit/771d897484b94f15e4ccc1fd50c1ae44d7e4f2cc))
* **release:** the pin-bump compile phase runs the composition gates (anchors on the patched source, syntax-only host and device compiles) before the lane build ([#1584](https://github.com/audiagentic/bigcherry/issues/1584)) ([78674f3](https://github.com/audiagentic/bigcherry/commit/78674f35f81ff83bc5ba9f1b991cdf68aad82b5c))


### Fixes

* **build:** the build cache GC reads bigcherry/v3 stored serving manifests ([#1524](https://github.com/audiagentic/bigcherry/issues/1524)) ([3c85503](https://github.com/audiagentic/bigcherry/commit/3c855033b5fb150b5a47e7149cdb728dd9b1993d))
* **lab:** the Flash-Next 8-session step time is gated at the baseline's tokens per step; re-record the parity baseline ([#1536](https://github.com/audiagentic/bigcherry/issues/1536)) ([031e57d](https://github.com/audiagentic/bigcherry/commit/031e57dc6320a59bf204d153e3a18a9ec018c027))
* **lab:** the unit harness builds with the lane's Release build type ([#1581](https://github.com/audiagentic/bigcherry/issues/1581)) ([441f4dd](https://github.com/audiagentic/bigcherry/commit/441f4dd2b99e75e65900ad239bccf028cdd1510a))
* **patch:** the validation producer imports write_json_atomic again (lost in [#1395](https://github.com/audiagentic/bigcherry/issues/1395)); a test for undefined names ([#1542](https://github.com/audiagentic/bigcherry/issues/1542)) ([2fc6f03](https://github.com/audiagentic/bigcherry/commit/2fc6f03d5b4b525a9fa3be5e1b2ded6067203e19))
* **radiance:** host-facts records drop the kernel builder's account and machine; forbidden-term email scan is linear on long lines ([#1517](https://github.com/audiagentic/bigcherry/issues/1517)) ([b987274](https://github.com/audiagentic/bigcherry/commit/b987274ea66ab7e249139a1d8acfdfea442cf5f6))
* **retention:** build GC reclaims every old unused build; only a live process, an installed release, a lock or age keep one ([#1529](https://github.com/audiagentic/bigcherry/issues/1529)) ([3eea194](https://github.com/audiagentic/bigcherry/commit/3eea1946ef95fbff028d318bff251c7b2e195cb7))


### Performance

* **libr3:** fused single-band IQR prefill tile (65-128 rows, no global plane) ([#1530](https://github.com/audiagentic/bigcherry/issues/1530)) ([c2cb8c1](https://github.com/audiagentic/bigcherry/commit/c2cb8c17b81b618a158c2ae325ba9c09171798c2))
* **libr3:** keep the IQR 16-row tile's integer sums native per scale group (IQR 1/6/8 streams -13/-19/-14%) ([#1505](https://github.com/audiagentic/bigcherry/issues/1505)) ([c681ba8](https://github.com/audiagentic/bigcherry/commit/c681ba8c41bf85a781778a3202c687ab87898e05))
* **libr3:** keep the IQR wide tile's integer sums native per scale block (17-64 rows -80%) ([#1515](https://github.com/audiagentic/bigcherry/issues/1515)) ([bc04229](https://github.com/audiagentic/bigcherry/commit/bc042299e64fc7a9cbfdc5f8c48b7453617751d8))
* **libr3:** keep the vocabulary head's integer sums native per scale block (IQR 6 streams -34%) ([#1501](https://github.com/audiagentic/bigcherry/issues/1501)) ([abcbb1f](https://github.com/audiagentic/bigcherry/commit/abcbb1f5eaf35f8b91119bad618250c71579ec13))
* **libr3:** load the IQR 16-row tile's token and weight fragments natively (IQR -1.2..-4.0% ms/step) ([#1507](https://github.com/audiagentic/bigcherry/issues/1507)) ([7692621](https://github.com/audiagentic/bigcherry/commit/76926216cfc2a098324685a89b635bbf488ace8f))
* **libr3:** native rewrites for the rotated IQR embedding gather, the NT4 vocabulary head and chained long 16-row tiles ([#1527](https://github.com/audiagentic/bigcherry/issues/1527)) ([bced315](https://github.com/audiagentic/bigcherry/commit/bced315cb24b0d1c5286dea7bbe71be64215e4be))
* **radiance:** uneven ownership accepts a vocabulary-weighted head (rad0064) ([#1498](https://github.com/audiagentic/bigcherry/issues/1498)) ([f8c4e99](https://github.com/audiagentic/bigcherry/commit/f8c4e99ce0d57638af171093243a4cbae8dd99e3))
* **radiance:** untested gfx1201 fused single-band IQR prefill patch (rad0065), de-conflicted from the libr3 rewrites ([#1538](https://github.com/audiagentic/bigcherry/issues/1538)) ([b0dafc7](https://github.com/audiagentic/bigcherry/commit/b0dafc7ae81bee64b1679cb1e4254d1f65a6ca3b))

## [1.69.7](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.69.6...bc-platform-1.69.7) (2026-11-24)


### Fixes

* **serving:** a stop during the measured writer ends cleanly; report classification at the deadline ([#1490](https://github.com/audiagentic/bigcherry/issues/1490)) ([e48e6d0](https://github.com/audiagentic/bigcherry/commit/e48e6d0ec38bee2704c2cc30f92a2da585739152))

## [1.69.6](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.69.5...bc-platform-1.69.6) (2026-11-23)


### Performance

* **libr3:** keep decode attention's WMMA sums native on the reached int8 and fp8 forms ([#1468](https://github.com/audiagentic/bigcherry/issues/1468)) ([2bb15b3](https://github.com/audiagentic/bigcherry/commit/2bb15b3f1bf94971f4a9c90218af59866bd25993))

## [1.69.5](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.69.4...bc-platform-1.69.5) (2026-11-23)


### Performance

* **libr3:** derive the K-parallel look-ahead from register occupancy (IQ8R 17-32 rows -5..-16%) ([#1462](https://github.com/audiagentic/bigcherry/issues/1462)) ([8debbf9](https://github.com/audiagentic/bigcherry/commit/8debbf9edb6ff3d2a326fab4b8a520489997f381))

## [1.69.4](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.69.3...bc-platform-1.69.4) (2026-11-23)


### Performance

* **libr3:** keep the logits head's 17-32 row int8 partials native per scale block ([#1457](https://github.com/audiagentic/bigcherry/issues/1457)) ([bf37039](https://github.com/audiagentic/bigcherry/commit/bf370391f5f2d05e04ee466a510d0a542d0cc8b1))

## [1.69.3](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.69.2...bc-platform-1.69.3) (2026-11-23)


### Performance

* **libr3:** serve the rotated 4-bit drafter row at 17-64 rows as 16-token launches (3.9x) ([#1453](https://github.com/audiagentic/bigcherry/issues/1453)) ([a11cab5](https://github.com/audiagentic/bigcherry/commit/a11cab58a37c0ae4e39a9c0020565d1e69d247ad))

## [1.69.2](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.69.1...bc-platform-1.69.2) (2026-11-23)


### Performance

* **libr3:** keep K-parallel int8 WMMA sums native per scale group (-28% nt2, -5% nt1) ([#1450](https://github.com/audiagentic/bigcherry/issues/1450)) ([9e9dd68](https://github.com/audiagentic/bigcherry/commit/9e9dd689c7926f7e96648a33d1510329f6a429be))

## [1.69.1](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.69.0...bc-platform-1.69.1) (2026-11-23)


### Performance

* **libr3:** keep the IQ8R K-parallel tile's 256-K unit loop rolled at two or more token tiles (VTP37) ([#1442](https://github.com/audiagentic/bigcherry/issues/1442)) ([29346d9](https://github.com/audiagentic/bigcherry/commit/29346d96b62c461cf4a600c04be2461e382771f0))

## [1.69.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.68.0...bc-platform-1.69.0) (2026-11-23)


### New and changed

* **serving:** wire the calibrating live policy through the manifest (off by default) ([#1384](https://github.com/audiagentic/bigcherry/issues/1384)) ([db97ee9](https://github.com/audiagentic/bigcherry/commit/db97ee90c3b60fb74ba748cc10919fec1a184281))


### Fixes

* **parity:** publish the launch record when the live policy ran without a calibration store ([#1428](https://github.com/audiagentic/bigcherry/issues/1428)) ([7ae5aa3](https://github.com/audiagentic/bigcherry/commit/7ae5aa3f32f4869edc1775300085f5154d3788fa))

## [1.68.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.67.0...bc-platform-1.68.0) (2026-11-23)


### New and changed

* **moe-remote:** calibrate the live policy from live heat (off by default) ([#1381](https://github.com/audiagentic/bigcherry/issues/1381)) ([7f88e6a](https://github.com/audiagentic/bigcherry/commit/7f88e6a39b13df8d09c8689cd6ac2a86549af9ee))

## [1.67.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.66.0...bc-platform-1.67.0) (2026-11-23)


### New and changed

* **ltx:** pipeline the issued TP FFN with reductions on the second lane ([#1416](https://github.com/audiagentic/bigcherry/issues/1416)) ([f7355c5](https://github.com/audiagentic/bigcherry/commit/f7355c52bb3e5ea4ee6aa315a1da785e8cdeefb0))
* **serving:** ingest the helper's calibration record from its log (off by default) ([#1375](https://github.com/audiagentic/bigcherry/issues/1375)) ([6bf0712](https://github.com/audiagentic/bigcherry/commit/6bf0712e17e90efc80f07240e7676da9bd340f60))

## [1.66.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.65.0...bc-platform-1.66.0) (2026-11-22)


### New and changed

* **serving:** bc-serve quality applies forced placement steps before scoring ([#1385](https://github.com/audiagentic/bigcherry/issues/1385)) ([110518d](https://github.com/audiagentic/bigcherry/commit/110518d9f970977935c55e3f83fd89d6870535ce))

## [1.65.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.64.1...bc-platform-1.65.0) (2026-11-22)


### New and changed

* **ltx:** declare the TP3 FFN, modulation and gated residual across all DiT blocks ([#1407](https://github.com/audiagentic/bigcherry/issues/1407)) ([d98914b](https://github.com/audiagentic/bigcherry/commit/d98914ba92bff208849c3a5c7af94057760117c2))

## [1.64.1](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.64.0...bc-platform-1.64.1) (2026-11-22)


### Fixes

* **release:** radiance release line lists the patch sets the 2.2 recipe uses ([#1408](https://github.com/audiagentic/bigcherry/issues/1408)) ([69cd518](https://github.com/audiagentic/bigcherry/commit/69cd518bf0b3172d7bb0bd1de3aae2a572ab3945))

## [1.64.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.63.4...bc-platform-1.64.0) (2026-11-22)


### New and changed

* **serving:** bc-serve quality records a KL reference; helper-kld records its own ([#1365](https://github.com/audiagentic/bigcherry/issues/1365)) ([21d5002](https://github.com/audiagentic/bigcherry/commit/21d50020a73d57bc6edfe4ea439825a4fe9d92f9))


### Fixes

* **serving:** authorize power apply by AGENT_INSTANCE only ([#1369](https://github.com/audiagentic/bigcherry/issues/1369)) ([b8f544e](https://github.com/audiagentic/bigcherry/commit/b8f544e36ef728e1ae2f60edcd161bdc00d70768))

## [1.63.4](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.63.3...bc-platform-1.63.4) (2026-11-22)


### Fixes

* **campaign:** require verified RCCL qualification before benchmark ([#1394](https://github.com/audiagentic/bigcherry/issues/1394)) ([1448943](https://github.com/audiagentic/bigcherry/commit/1448943beedcb45949861a5d5058710a81666db3))

## [1.63.3](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.63.2...bc-platform-1.63.3) (2026-11-22)


### Fixes

* **profiling:** refuse unattested RCCL channel candidates ([#1390](https://github.com/audiagentic/bigcherry/issues/1390)) ([e832084](https://github.com/audiagentic/bigcherry/commit/e8320843c3d0ebe4d39a059c17d9beb3c5fdf89a))
* **profiling:** reject conflicting RCCL plan observations ([#1391](https://github.com/audiagentic/bigcherry/issues/1391)) ([750e52e](https://github.com/audiagentic/bigcherry/commit/750e52eedede57076abaf589f12cefe88167936e))
* **profiling:** require nonnegative RCCL error counts ([#1393](https://github.com/audiagentic/bigcherry/issues/1393)) ([17e3ed1](https://github.com/audiagentic/bigcherry/commit/17e3ed16f677d55aa6a4f4255196e46defa62e62))

## [1.63.2](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.63.1...bc-platform-1.63.2) (2026-11-22)


### Fixes

* **tests:** the declared moe-remote test list includes r3_bootstrap_timing_test (red on main since [#1347](https://github.com/audiagentic/bigcherry/issues/1347)) ([#1364](https://github.com/audiagentic/bigcherry/issues/1364)) ([87fa31c](https://github.com/audiagentic/bigcherry/commit/87fa31ce6c070a5fb40b81bdc71ceaf7db8102f4))


### Performance

* a start hashes neither the runtime nor the installed prefix when nothing changed ([#1330](https://github.com/audiagentic/bigcherry/issues/1330)) ([336942d](https://github.com/audiagentic/bigcherry/commit/336942dff18b41dfed652a291218e2000769aae3))
* **moe-remote:** time the helper expert bootstrap stages at startup ([#1347](https://github.com/audiagentic/bigcherry/issues/1347)) ([ac4e07e](https://github.com/audiagentic/bigcherry/commit/ac4e07e7e04e2ec2fe82f576a8fd3b4cdc3e3d5e))
* run the session tests as four balanced CTest groups and ctest in parallel ([#1343](https://github.com/audiagentic/bigcherry/issues/1343)) ([ca3d68d](https://github.com/audiagentic/bigcherry/commit/ca3d68df282c15c1638321b0b5cb3bb471cdddec))

## [1.63.1](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.63.0...bc-platform-1.63.1) (2026-11-22)


### Fixes

* **serving:** decide a second prefix of the same release as a carry up front ([#1344](https://github.com/audiagentic/bigcherry/issues/1344)) ([223158b](https://github.com/audiagentic/bigcherry/commit/223158b53e7bd1e7477d6e9ab96f74c587c75bc1))
* **serving:** replay a stored plan for the same config and the same run ([#1341](https://github.com/audiagentic/bigcherry/issues/1341)) ([4a8ce39](https://github.com/audiagentic/bigcherry/commit/4a8ce3907d2827f26d0793b05bd6cec9045307b0))
* **serving:** the session control socket refuses unsafe permissions and other users ([#1339](https://github.com/audiagentic/bigcherry/issues/1339)) ([8f38f51](https://github.com/audiagentic/bigcherry/commit/8f38f51bcd66ac53040c63672001f610036e053b))

## [1.63.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.62.1...bc-platform-1.63.0) (2026-11-22)


### New and changed

* **serving:** name why a stored plan was or was not reused ([#1332](https://github.com/audiagentic/bigcherry/issues/1332)) ([437a735](https://github.com/audiagentic/bigcherry/commit/437a73571c843c8ea35eefead595e33a62add3a3))


### Fixes

* **lab:** profile helpers through the native owner without broad process kills ([#1331](https://github.com/audiagentic/bigcherry/issues/1331)) ([e146b9b](https://github.com/audiagentic/bigcherry/commit/e146b9bd23516e148050d456c8d0f7752397049b))
* **serving:** the stored-plan key excludes per-start values of helper configs ([#1319](https://github.com/audiagentic/bigcherry/issues/1319)) ([7e6ef9e](https://github.com/audiagentic/bigcherry/commit/7e6ef9ec4ec2c5bfcee8fba8dae6adbbad78992e))

## [1.62.1](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.62.0...bc-platform-1.62.1) (2026-11-22)


### Fixes

* **ltx:** close C06 AQL coordinate allocation leak ([#1316](https://github.com/audiagentic/bigcherry/issues/1316)) ([6336353](https://github.com/audiagentic/bigcherry/commit/633635392adc2b4bc1ea7edad6f61eec7413b307))

## [1.62.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.61.2...bc-platform-1.62.0) (2026-11-22)


### New and changed

* **radiance:** engine-owned remote-MoE generation replaces the process-global registry (RUM06) ([#1272](https://github.com/audiagentic/bigcherry/issues/1272)) ([e8fea77](https://github.com/audiagentic/bigcherry/commit/e8fea775d7c948a0c17147b5861e629a21e2ab2c))


### Performance

* **serving:** compute the runtime identity once per start ([#1305](https://github.com/audiagentic/bigcherry/issues/1305)) ([bbd998b](https://github.com/audiagentic/bigcherry/commit/bbd998b7f30b24746060c7eba2aa35bcd38539d8))

## [1.61.2](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.61.1...bc-platform-1.61.2) (2026-11-22)


### Fixes

* **radiance:** take the parity launch calibration key from the owner session record ([#1299](https://github.com/audiagentic/bigcherry/issues/1299)) ([812b5a8](https://github.com/audiagentic/bigcherry/commit/812b5a8948c82e90ab8c12193ace7883859c78aa))

## [1.61.1](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.61.0...bc-platform-1.61.1) (2026-11-22)


### Fixes

* **radiance:** a different installed build reuses the stored plan (runtime home is not part of the key) ([#1286](https://github.com/audiagentic/bigcherry/issues/1286)) ([a21694e](https://github.com/audiagentic/bigcherry/commit/a21694e7fc996335ddef13467b5a60ba76fe5d07))

## [1.61.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.60.0...bc-platform-1.61.0) (2026-11-22)


### New and changed

* **release:** pin-bump sets and clears release-as itself; CI checks the release line ([#1282](https://github.com/audiagentic/bigcherry/issues/1282)) ([8f8c91d](https://github.com/audiagentic/bigcherry/commit/8f8c91d0ed5b35b7f44a6abe78e73cc743494896))

## [1.60.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.59.0...bc-platform-1.60.0) (2026-11-22)


### New and changed

* **radiance:** a named start reuses the last measured plan; model identity is stat-based ([#1275](https://github.com/audiagentic/bigcherry/issues/1275)) ([0856a60](https://github.com/audiagentic/bigcherry/commit/0856a60e151b69194fc6773dff4555f21a4bb5e1))
* **radiance:** a named start under another build seals the stored measurement again instead of measuring ([#1279](https://github.com/audiagentic/bigcherry/issues/1279)) ([b84303f](https://github.com/audiagentic/bigcherry/commit/b84303f674d78b64f2fa2e9be027bc729c9156f5))
* **radiance:** rad0055 opt-in per-rank step phase trace for native serving (RUM09) ([#1269](https://github.com/audiagentic/bigcherry/issues/1269)) ([9c218aa](https://github.com/audiagentic/bigcherry/commit/9c218aad0ec1002b531f36e9e70eea8583a2600b))

## [1.59.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.58.2...bc-platform-1.59.0) (2026-11-21)


### New and changed

* **radiance:** migrate to upstream 2.2.0 native serving ([#1167](https://github.com/audiagentic/bigcherry/issues/1167)) ([4cb1925](https://github.com/audiagentic/bigcherry/commit/4cb1925c12f8c0c62127c08951bdcaffaa9a4159))

## [1.58.2](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.58.1...bc-platform-1.58.2) (2026-11-21)


### Fixes

* **tests:** make tool tests hermetic (stub pgrep, exec temp dir, env restore, stale fixture) ([#1257](https://github.com/audiagentic/bigcherry/issues/1257)) ([a9824f2](https://github.com/audiagentic/bigcherry/commit/a9824f2077791a0fbdff3bc5a86ac7f213776b21))

## [1.58.1](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.58.0...bc-platform-1.58.1) (2026-11-20)


### Fixes

* **hygiene:** accept GitHub noreply commit attribution trailers ([#1251](https://github.com/audiagentic/bigcherry/issues/1251)) ([1eb64df](https://github.com/audiagentic/bigcherry/commit/1eb64dffe606ec0b6a6c82f605f604f9d32242a1))

## [1.58.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.57.0...bc-platform-1.58.0) (2026-11-20)


### New and changed

* **core:** sealed measurement-start host facts for Radiance records (MRC02) ([#1238](https://github.com/audiagentic/bigcherry/issues/1238)) ([1f5f6a1](https://github.com/audiagentic/bigcherry/commit/1f5f6a1a5e31bafa10ba8aafd9a2b7f313dc3984))

## [1.57.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.56.0...bc-platform-1.57.0) (2026-11-20)


### New and changed

* **core:** Radiance feature registry and strict production status (MRC03) ([#1230](https://github.com/audiagentic/bigcherry/issues/1230)) ([71acad4](https://github.com/audiagentic/bigcherry/commit/71acad45621c1e68cf6df90778a64b4d9c3b5d4a))

## [1.56.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.55.0...bc-platform-1.56.0) (2026-11-20)


### New and changed

* **measurement:** one canonical Radiance results path (MRC06) ([#1231](https://github.com/audiagentic/bigcherry/issues/1231)) ([9d8ed4b](https://github.com/audiagentic/bigcherry/commit/9d8ed4bb5a200ff070f466e5df1f0729bc64bc51))
* **release:** patch-promote --diagnostic from an experiment, gates after the change ([#1229](https://github.com/audiagentic/bigcherry/issues/1229)) ([2caf1f7](https://github.com/audiagentic/bigcherry/commit/2caf1f79e1e8dd88932f89f8a2a4e93dd5558e56))

## [1.55.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.54.0...bc-platform-1.55.0) (2026-11-19)


### New and changed

* **core:** link verified run records and expose results put query ([#1213](https://github.com/audiagentic/bigcherry/issues/1213)) ([75b63ba](https://github.com/audiagentic/bigcherry/commit/75b63ba62210e989ad59d8993d955412f586e381))
* **results:** make parity baseline compare portable record consumers ([#1214](https://github.com/audiagentic/bigcherry/issues/1214)) ([d611e79](https://github.com/audiagentic/bigcherry/commit/d611e79970a2296ef6904e56592fc5b468c9d1d7))

## [1.54.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.53.0...bc-platform-1.54.0) (2026-11-19)


### New and changed

* **calibration:** platform calibration-record store v1 (MRC04 slice 1) ([#1199](https://github.com/audiagentic/bigcherry/issues/1199)) ([84b2065](https://github.com/audiagentic/bigcherry/commit/84b2065ef6387aca6bf667a0292f6b42d3658211))
* **measurement:** migrate workload, llama.cpp and experiment producers to run records ([#1205](https://github.com/audiagentic/bigcherry/issues/1205)) ([1a8d9a8](https://github.com/audiagentic/bigcherry/commit/1a8d9a87904244cfe4f38465aec461d9c643a3d0))
* **measurement:** native calibration and lab probes as run records (MRC06 slice 3) ([#1209](https://github.com/audiagentic/bigcherry/issues/1209)) ([82fa90e](https://github.com/audiagentic/bigcherry/commit/82fa90e0f90403f98272d430c6c903c77610822e))
* **measurement:** publish parity launches as v1 run records ([#1203](https://github.com/audiagentic/bigcherry/issues/1203)) ([98581ad](https://github.com/audiagentic/bigcherry/commit/98581ad61c1cb5db7f7817db2c9eedaa4548d758))


### Fixes

* **radiance:** measure the combine thread knee and derive from the affinity set ([#1206](https://github.com/audiagentic/bigcherry/issues/1206)) ([d90c57e](https://github.com/audiagentic/bigcherry/commit/d90c57e40c711e9408a2d0544520a39d77c4124f))

## [1.53.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.52.0...bc-platform-1.53.0) (2026-11-19)


### New and changed

* **core:** add platform run-record v1 store and queries ([#1188](https://github.com/audiagentic/bigcherry/issues/1188)) ([dec549f](https://github.com/audiagentic/bigcherry/commit/dec549f8d4efa5565190dfd5d245574508a490ac))
* **core:** collect platform host facts for run records (MRC02) ([#1191](https://github.com/audiagentic/bigcherry/issues/1191)) ([0687764](https://github.com/audiagentic/bigcherry/commit/0687764388d71adf6b7623d56e1cdc051c1d9457))
* **radiance:** build with the FFmpeg media decoder; image input modes measured ([#1189](https://github.com/audiagentic/bigcherry/issues/1189)) ([5820391](https://github.com/audiagentic/bigcherry/commit/5820391c817571a66033d27e8981afeee8c08b42))
* **radiance:** ship bf16_i8 KV as named configs (TP3 27B, Flash-Next at 4 sessions) with evidence ([#1184](https://github.com/audiagentic/bigcherry/issues/1184)) ([358ddd1](https://github.com/audiagentic/bigcherry/commit/358ddd197de6e96310033ae69e6ff90b4ef17b29))
* **results:** add portable baselines compare and history (MRC05) ([#1198](https://github.com/audiagentic/bigcherry/issues/1198)) ([78c1b86](https://github.com/audiagentic/bigcherry/commit/78c1b8629acfb017ff4aa5d0875c6f5b8db27fc5))
* **serving:** publish native feature states at startup ([#1195](https://github.com/audiagentic/bigcherry/issues/1195)) ([7c73af9](https://github.com/audiagentic/bigcherry/commit/7c73af98fb5b23a32a1309cc2b4b5551dfda371a))


### Fixes

* **radiance:** ship release heat seeds and default session recording ([#1197](https://github.com/audiagentic/bigcherry/issues/1197)) ([bf27b43](https://github.com/audiagentic/bigcherry/commit/bf27b433839cdbed161f301c564b7893b398b407))
* **release:** keep ELF debug symbols outside bundle staging ([#1187](https://github.com/audiagentic/bigcherry/issues/1187)) ([84e12a1](https://github.com/audiagentic/bigcherry/commit/84e12a17fe87ae0dbb6fbcc3cf7c6db56c41b718))

## [1.52.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.51.3...bc-platform-1.52.0) (2026-11-19)


### New and changed

* **build:** retry a cmake build once when the compiler dies from a signal and record it ([#1175](https://github.com/audiagentic/bigcherry/issues/1175)) ([352abdb](https://github.com/audiagentic/bigcherry/commit/352abdb380ab382ef3590ddc70102e23249a3967))
* **lab:** parity harness experiment sets and a current-main Flash-Next baseline ([#1165](https://github.com/audiagentic/bigcherry/issues/1165)) ([f605d2c](https://github.com/audiagentic/bigcherry/commit/f605d2c5619e3f86692a870567cbf97ead89b60c))
* **lab:** parity harness warmup override for policy-on experiment arms ([#1178](https://github.com/audiagentic/bigcherry/issues/1178)) ([31bd5b9](https://github.com/audiagentic/bigcherry/commit/31bd5b9e9e0b7a2430955a22adccf3b3047bccf2))


### Fixes

* **build:** configure a radiance component in its own tree when the shared build dir's cache pins another source path ([#1172](https://github.com/audiagentic/bigcherry/issues/1172)) ([a655e96](https://github.com/audiagentic/bigcherry/commit/a655e96989655cdda2f19bf67865570737c71d3c))
* **lab:** parity harness uses the Flash-Next mixed heat the launcher defaulted to ([#1168](https://github.com/audiagentic/bigcherry/issues/1168)) ([5c500c5](https://github.com/audiagentic/bigcherry/commit/5c500c5f6647e086879fe9abd3138fb051cc4a52))
* **serving:** accept the boot placement in the runtime policy receipt ([#1176](https://github.com/audiagentic/bigcherry/issues/1176)) ([fd6dbcd](https://github.com/audiagentic/bigcherry/commit/fd6dbcd09a015eb9d32e55d6eb6ecb846b131fcc))
* **serving:** hash GPU identity, not live VRAM use, in the S8 inventory digest ([#1181](https://github.com/audiagentic/bigcherry/issues/1181)) ([f47633e](https://github.com/audiagentic/bigcherry/commit/f47633e917da9e7768112006d2fcce224f7684a5))
* **serving:** live-policy calibration has its own key, shared by the calibration run and production ([#1169](https://github.com/audiagentic/bigcherry/issues/1169)) ([25ac566](https://github.com/audiagentic/bigcherry/commit/25ac566b95401e105a90842b7ba863c69233c289))
* **serving:** re-read a mismatched heat proof for the declared publication period and name the differing field ([#1183](https://github.com/audiagentic/bigcherry/issues/1183)) ([5e814a1](https://github.com/audiagentic/bigcherry/commit/5e814a1d8947de8b1c8de2f8406435af96a6b6c6))
* **serving:** refuse unwatermarked calibration heat and bound the no-feed wait ([#1162](https://github.com/audiagentic/bigcherry/issues/1162)) ([1e4bc57](https://github.com/audiagentic/bigcherry/commit/1e4bc572304f1b60206cb5359e4614e11fcfd5b3))
* **serving:** replay a stored policy-on manifest for an unchanged config ([#1177](https://github.com/audiagentic/bigcherry/issues/1177)) ([409d3a1](https://github.com/audiagentic/bigcherry/commit/409d3a1b0fdf67e3a9ab775f39331e6667992482))
* **serving:** wait for the first counted heat snapshot at startup and name the failing check in a heat refusal ([#1174](https://github.com/audiagentic/bigcherry/issues/1174)) ([9aa70b0](https://github.com/audiagentic/bigcherry/commit/9aa70b0623a5be6ec36fa7356995699d1ba0c776))

## [1.51.3](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.51.2...bc-platform-1.51.3) (2026-11-18)


### Fixes

* **lab:** parity harness defaults to the stock power profile ([#1160](https://github.com/audiagentic/bigcherry/issues/1160)) ([f34412e](https://github.com/audiagentic/bigcherry/commit/f34412e6fd905e50799a3420d993820002bc202b))

## [1.51.2](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.51.1...bc-platform-1.51.2) (2026-11-18)


### Fixes

* **lab:** parity harness names the build's radiance_home for bc-serve ([#1158](https://github.com/audiagentic/bigcherry/issues/1158)) ([ac8f106](https://github.com/audiagentic/bigcherry/commit/ac8f1065514e54face2b61fb890e9f7936289d0a))

## [1.51.1](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.51.0...bc-platform-1.51.1) (2026-11-18)


### Fixes

* **lab:** S15 projection treats live VRAM readings and the owner heat nonce as observations ([#1154](https://github.com/audiagentic/bigcherry/issues/1154)) ([bda5538](https://github.com/audiagentic/bigcherry/commit/bda55382b6eeffd2b0fb07e67c5c418583b5dce1))

## [1.51.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.50.6...bc-platform-1.51.0) (2026-11-18)


### New and changed

* **lab:** record the Flash-Next mixed-workload route heat ([#1150](https://github.com/audiagentic/bigcherry/issues/1150)) ([b8612d8](https://github.com/audiagentic/bigcherry/commit/b8612d88e753f443b88d75f8cf6acad2661db241))

## [1.50.6](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.50.5...bc-platform-1.50.6) (2026-11-18)


### Fixes

* **serving:** wait for helper VRAM release before the final manifest write ([#1147](https://github.com/audiagentic/bigcherry/issues/1147)) ([ec0ca83](https://github.com/audiagentic/bigcherry/commit/ec0ca833bf89280453dcb4a5b5af9bbd7b6b0793))

## [1.50.5](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.50.4...bc-platform-1.50.5) (2026-11-18)


### Fixes

* **lab:** S15 runs both arms with the disk n-gram placement ([#1146](https://github.com/audiagentic/bigcherry/issues/1146)) ([89a2e4d](https://github.com/audiagentic/bigcherry/commit/89a2e4d969662b0eca3dc3560a0a5dbda5cd3fcb))
* **release:** trim the engine asset (debug split, no benchmark catalogs) ([#1143](https://github.com/audiagentic/bigcherry/issues/1143)) ([758a426](https://github.com/audiagentic/bigcherry/commit/758a42656daa0b2927b28aa82aea0a3717a584d8))

## [1.50.4](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.50.3...bc-platform-1.50.4) (2026-11-18)


### Fixes

* **lab:** S15 control arm gets the layout definitions its resource derivation needs ([#1141](https://github.com/audiagentic/bigcherry/issues/1141)) ([57bfd57](https://github.com/audiagentic/bigcherry/commit/57bfd5730cd6caa83917b781cc96dc7e0a6c796c))
* **lab:** S15 control arm uses the site file's route-heat file ([#1139](https://github.com/audiagentic/bigcherry/issues/1139)) ([8484b54](https://github.com/audiagentic/bigcherry/commit/8484b54fabb058f47d91178fc9a165e8593a944a))
* **lab:** S15 driver can pin one host pool for both arms ([#1142](https://github.com/audiagentic/bigcherry/issues/1142)) ([85577bb](https://github.com/audiagentic/bigcherry/commit/85577bb754add7d1249cfe58b88fa0b81e426101))

## [1.50.3](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.50.2...bc-platform-1.50.3) (2026-11-18)


### Fixes

* **lab:** S15 capture reads a replayed start's pinned manifest descriptor; one pair per cohort by default ([#1137](https://github.com/audiagentic/bigcherry/issues/1137)) ([c9b9e30](https://github.com/audiagentic/bigcherry/commit/c9b9e30cc9f70aa37254957d8a7161b70f37c94e))

## [1.50.2](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.50.1...bc-platform-1.50.2) (2026-11-18)


### Fixes

* **lab:** S15 driver tolerates a slow bc-serve status and passes the model root to arm A ([#1134](https://github.com/audiagentic/bigcherry/issues/1134)) ([3c301e2](https://github.com/audiagentic/bigcherry/commit/3c301e23a77cb580dc4ebda463d55cef83c74032))
* **lab:** S15 projection treats per-start host memory readings as live observations ([#1136](https://github.com/audiagentic/bigcherry/issues/1136)) ([b50ed29](https://github.com/audiagentic/bigcherry/commit/b50ed29b3a95d71fb6381055b012e5c76e55513e))

## [1.50.1](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.50.0...bc-platform-1.50.1) (2026-11-18)


### Fixes

* **release:** refuse unflagged engine downgrades ([#1122](https://github.com/audiagentic/bigcherry/issues/1122)) ([1ec2465](https://github.com/audiagentic/bigcherry/commit/1ec24652bc72019cf794095092171facbb47e88e))
* **serving:** verify installed release before native startup ([#1121](https://github.com/audiagentic/bigcherry/issues/1121)) ([b305cdd](https://github.com/audiagentic/bigcherry/commit/b305cdd35c722423e136144890d1abeeb44f1bfa))

## [1.50.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.49.1...bc-platform-1.50.0) (2026-11-18)


### New and changed

* **radiance:** enforce declared component coupling on pin bumps ([#1114](https://github.com/audiagentic/bigcherry/issues/1114)) ([4012cbe](https://github.com/audiagentic/bigcherry/commit/4012cbe32c832cc6388e883a68a6e61805948499))

## [1.49.1](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.49.0...bc-platform-1.49.1) (2026-11-18)


### Fixes

* **release:** bind Radiance asset to all component revisions ([#1106](https://github.com/audiagentic/bigcherry/issues/1106)) ([0394be4](https://github.com/audiagentic/bigcherry/commit/0394be4afdc4d0d12bd59a8eae83add2f3e2259c))

## [1.49.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.48.2...bc-platform-1.49.0) (2026-11-18)


### New and changed

* **serving:** add native observe-only lab experiment mode ([#1095](https://github.com/audiagentic/bigcherry/issues/1095)) ([9293d53](https://github.com/audiagentic/bigcherry/commit/9293d537119596d407e53d8340714229c324d508))


### Fixes

* **test:** restore truncated S15 projection tail ([#1104](https://github.com/audiagentic/bigcherry/issues/1104)) ([ecc91c0](https://github.com/audiagentic/bigcherry/commit/ecc91c0d2eb6f76b247d6d8c5e5ae667140ab755))

## [1.48.2](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.48.1...bc-platform-1.48.2) (2026-11-18)


### Fixes

* **serving:** accept intentional S15 missing-role rejection ([#1098](https://github.com/audiagentic/bigcherry/issues/1098)) ([7cf94f9](https://github.com/audiagentic/bigcherry/commit/7cf94f93f9f74b07be0b2b2a5aced8deaaeb3bfc))

## [1.48.1](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.48.0...bc-platform-1.48.1) (2026-11-18)


### Fixes

* **serving:** bind S15 process captures to manifest roles ([#1093](https://github.com/audiagentic/bigcherry/issues/1093)) ([f2c69bd](https://github.com/audiagentic/bigcherry/commit/f2c69bd07f1022e43ca9e81b3bc59368d7d23e24))

## [1.48.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.47.0...bc-platform-1.48.0) (2026-11-18)


### New and changed

* **host:** preserve reproducible GFXOFF kernel patch and rebuild recipe ([#1090](https://github.com/audiagentic/bigcherry/issues/1090)) ([d1b2d16](https://github.com/audiagentic/bigcherry/commit/d1b2d16b2030c58881ae382b9f605d9be0588605))

## [1.47.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.46.0...bc-platform-1.47.0) (2026-11-18)


### New and changed

* **release:** publish verified Python-free engine bundle ([#1086](https://github.com/audiagentic/bigcherry/issues/1086)) ([98d481c](https://github.com/audiagentic/bigcherry/commit/98d481cc836d71685ee9c0e57214dde7a9ba6529))

## [1.46.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.45.0...bc-platform-1.46.0) (2026-11-17)


### New and changed

* **release:** add native verified engine installation and rollback ([#1079](https://github.com/audiagentic/bigcherry/issues/1079)) ([3b61388](https://github.com/audiagentic/bigcherry/commit/3b613883c7eccdc1cbbbbbde879de361774a5e34))

## [1.45.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.44.0...bc-platform-1.45.0) (2026-11-17)


### New and changed

* **radiance:** launch-sized LDS for GEMV kernels and pre-launch dispatch to grouped GEMM (RCS13 step 2) ([#946](https://github.com/audiagentic/bigcherry/issues/946)) ([0b93cb8](https://github.com/audiagentic/bigcherry/commit/0b93cb8840ccc46e9cf6d78271b7d6ac375061b3))
* **release:** package RSC12 configs in Python-free engine assets ([#1077](https://github.com/audiagentic/bigcherry/issues/1077)) ([0ee5fee](https://github.com/audiagentic/bigcherry/commit/0ee5fee4e68136896e917d14d6e585e0e5c95592))


### Fixes

* **serving:** finalize RSC02 replay validation and lint ([#1074](https://github.com/audiagentic/bigcherry/issues/1074)) ([eb2fc8e](https://github.com/audiagentic/bigcherry/commit/eb2fc8e6a1649a35f765b048f580c7cd62847143))

## [1.44.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.43.0...bc-platform-1.44.0) (2026-11-17)


### New and changed

* **core:** adopt legacy flat runs with scanned build references so the build GC can classify them ([#1026](https://github.com/audiagentic/bigcherry/issues/1026)) ([6ca4ed7](https://github.com/audiagentic/bigcherry/commit/6ca4ed7761b7ab34fb5ee034e5063fe1f06879e4))
* **core:** clean --builds, a guarded build cache GC (WSL09) ([#1017](https://github.com/audiagentic/bigcherry/issues/1017)) ([98d296a](https://github.com/audiagentic/bigcherry/commit/98d296a630486ba44c7b17a63308379607bb9a35))
* **lab:** keep the perf51 heat files in the repo as data and the run logs as evidence ([#1038](https://github.com/audiagentic/bigcherry/issues/1038)) ([dedaf12](https://github.com/audiagentic/bigcherry/commit/dedaf122f4f54526b66850390f639cf19983c9f9))
* **layout:** opt-in qwen27b-tp3-int8-556 (int8 TP3 split 5,5,6) with its KLD gate (VTP36) ([#957](https://github.com/audiagentic/bigcherry/issues/957)) ([493d020](https://github.com/audiagentic/bigcherry/commit/493d0206682e1e027e96878da255b7e1a7ad6d51))
* **libr3:** selftest pins the narrow int8 GEMM's waves and token tiles (VTP37 3a) ([#970](https://github.com/audiagentic/bigcherry/issues/970)) ([1496f70](https://github.com/audiagentic/bigcherry/commit/1496f7032a8e4e11475ed359d72108dcb3c3174c))
* **patch:** diagnostic patch state and source classes; where-it-builds rule (PRQ05) ([#995](https://github.com/audiagentic/bigcherry/issues/995)) ([b82d843](https://github.com/audiagentic/bigcherry/commit/b82d843610a18454a4119e1ccf7634a7d4189247))
* **patch:** migrate diagnostics to the diagnostic state; enforce source-class states (PRQ05) ([#1005](https://github.com/audiagentic/bigcherry/issues/1005)) ([a81b2cf](https://github.com/audiagentic/bigcherry/commit/a81b2cfbbef93841e3d059f78eeff43fd4754e1e))
* **patch:** promote rad0005_mp4_ffmpeg6_writer ([#993](https://github.com/audiagentic/bigcherry/issues/993)) ([9355240](https://github.com/audiagentic/bigcherry/commit/9355240770014f12543100913b4fb463f08347b6))
* **patch:** promote rad0012_helper_kernel_config ([#987](https://github.com/audiagentic/bigcherry/issues/987)) ([c096864](https://github.com/audiagentic/bigcherry/commit/c096864722c2b8b801547d52d5a581d727b1b323))
* **patch:** promote rad0016_vtp14_rank_code_selection, rad0017_vtp14_n3_shared_rendezvous, rad0018_vtp14_n2_tp_ownership, rad0019_vtp14_n2_tp_ownership_fp8 ([#983](https://github.com/audiagentic/bigcherry/issues/983)) ([33c8040](https://github.com/audiagentic/bigcherry/commit/33c8040300c4f210f6396f2a31d6e1fdbd444cdc))
* **patch:** promote rad0020_vtp14_tp3_pipelined_prefill, rad0025_multiseq_pipelined_prefill, rad0026_mixed_pipelined_prefill, rad0027_mixed_one_pipelined_prefill ([#984](https://github.com/audiagentic/bigcherry/issues/984)) ([f80314d](https://github.com/audiagentic/bigcherry/commit/f80314d3581e9e3e2956bca3c49e5f62f1cd674e))
* **patch:** promote rad0021_vtp14_weighted_twoshot_3rank, rad0022_tune_pin, rad0024_ts3_decode, rad0031_ts_timeline, rad0032_ts3_duplex, rad0033_ts3_once ([#985](https://github.com/audiagentic/bigcherry/issues/985)) ([0dbfcce](https://github.com/audiagentic/bigcherry/commit/0dbfcce858475a6311b4054ca3e3853908ef8bb7))
* **patch:** promote rad0028_rank_consistent_block_drafts, rad0029_rank_own_split ([#986](https://github.com/audiagentic/bigcherry/issues/986)) ([5c828d8](https://github.com/audiagentic/bigcherry/commit/5c828d80e0e59257b9eaf0958b39d42e8a8dbb7e))
* **patch:** promote rad0030_int8_pipelined_prefill, rad0036_prefill_governor ([#992](https://github.com/audiagentic/bigcherry/issues/992)) ([d9920ee](https://github.com/audiagentic/bigcherry/commit/d9920eef153c33f7dec68efbb718d5433e224e86))
* **patch:** promote rad0037_bf16_fp8_kv, rad0038_bf16_i8_kv, rad0040_kv_layout_table, rad0041_kv_b16_flashnext ([#1033](https://github.com/audiagentic/bigcherry/issues/1033)) ([ff48b48](https://github.com/audiagentic/bigcherry/commit/ff48b48ad81b8632d521ade80b9b201bef636b9d))
* **radiance:** -long configs use the token-budget prefill governor (VTP42) ([#980](https://github.com/audiagentic/bigcherry/issues/980)) ([e368ff1](https://github.com/audiagentic/bigcherry/commit/e368ff10f2f693ffd7ceaa02abb85012166eb230))
* **radiance:** bc-serve serve|start|stop|status, the engine-only session owner (RSC02 step 1) ([#963](https://github.com/audiagentic/bigcherry/issues/963)) ([30bc6ad](https://github.com/audiagentic/bigcherry/commit/30bc6ad8c887045920624f94489a56c1dd55a1dd))
* **radiance:** bf16_fp8 and bf16_i8 KV caches (rad0037, rad0038; VTP43) ([#994](https://github.com/audiagentic/bigcherry/issues/994)) ([9c6f658](https://github.com/audiagentic/bigcherry/commit/9c6f6586cc4ecdd3cf47a3fcac175d91d4b3633a))
* **radiance:** cap concurrent long prefills (rad0034, opt-in) and interleave 2 on the -long configs (VTP39) ([#974](https://github.com/audiagentic/bigcherry/issues/974)) ([4b2278a](https://github.com/audiagentic/bigcherry/commit/4b2278a606579a8f9d4e79a2fdd84c956e23ef4d))
* **radiance:** every rank its own VRAM split in an uneven dense world (rad0029); VTP33 ([#923](https://github.com/audiagentic/bigcherry/issues/923)) ([1228236](https://github.com/audiagentic/bigcherry/commit/1228236da9bcaee26479c490552057428035ebaf))
* **radiance:** inactive credited heat source, policy oracle and heat ring (RHP02 B1, B2) ([#1010](https://github.com/audiagentic/bigcherry/issues/1010)) ([38086f3](https://github.com/audiagentic/bigcherry/commit/38086f33e364656b1ed4bcbabc799826235ab7ec))
* **radiance:** inactive CreditedEngineSource and old-vs-new policy oracle (RHP02 B1) ([#955](https://github.com/audiagentic/bigcherry/issues/955)) ([18e5bd4](https://github.com/audiagentic/bigcherry/commit/18e5bd4b255b2bdb8fe81eea4c53b1a3c1ce49ff))
* **radiance:** inactive moe heat observer ABI package rad0031 (RHP02 slice A) ([#942](https://github.com/audiagentic/bigcherry/issues/942)) ([6192d18](https://github.com/audiagentic/bigcherry/commit/6192d183fadcd93bb001e0cfac4d060344903287))
* **radiance:** inactive v26 worker topology, epoch ACK proof and resource plan (RCS14 gate C subset) ([#947](https://github.com/audiagentic/bigcherry/issues/947)) ([08cba6b](https://github.com/audiagentic/bigcherry/commit/08cba6bd6fe2a0d9c8ff904a44d69a21eef126b1))
* **radiance:** int8 TP3 pipelined prefill (rad0030); qwen27b-tp3-int8 turns it on (VTP37) ([#935](https://github.com/audiagentic/bigcherry/issues/935)) ([6764134](https://github.com/audiagentic/bigcherry/commit/676413450b81c8f710c1c0209b1da0c531bf164b))
* **radiance:** libr3 gfx1100 native prefill attention serves KV-split launches (RAD52) ([#969](https://github.com/audiagentic/bigcherry/issues/969)) ([e74567b](https://github.com/audiagentic/bigcherry/commit/e74567baede441dae98e68aa40df05558deb34d9))
* **radiance:** live v26 topology cutover (RCS14) ([#1014](https://github.com/audiagentic/bigcherry/issues/1014)) ([d032876](https://github.com/audiagentic/bigcherry/commit/d032876232039378017a31ae1cd0d4456ce154ff))
* **radiance:** pipeline TP3 prefill in mixed decode+prefill steps (rad0026); VTP31 experiment 9 ([#914](https://github.com/audiagentic/bigcherry/issues/914)) ([ccbe5c0](https://github.com/audiagentic/bigcherry/commit/ccbe5c098ff55027f527172be95e8a0142aa064a))
* **radiance:** pipeline TP3 prefill of one prompt beside decode rows (rad0027); VTP31 experiment 11 ([#916](https://github.com/audiagentic/bigcherry/issues/916)) ([1b336b8](https://github.com/audiagentic/bigcherry/commit/1b336b8e4a14f670e37b976731b2ea7543bc5d89))
* **radiance:** prefill governor replaces the prefill cap, threshold and order options (rad0036; VTP42) ([#978](https://github.com/audiagentic/bigcherry/issues/978)) ([b384cc2](https://github.com/audiagentic/bigcherry/commit/b384cc24e0697ba7f64954a5e78c519d574ec2da))
* **radiance:** prefill order by remaining work, long-prefill threshold and age limit (rad0035, opt-in; VTP41) ([#977](https://github.com/audiagentic/bigcherry/issues/977)) ([fc8c37e](https://github.com/audiagentic/bigcherry/commit/fc8c37e747db3c311e99588d0b57cc48af92a15b))
* **radiance:** production source guard, validated-only and vendor on the pin (PRQ04) ([#990](https://github.com/audiagentic/bigcherry/issues/990)) ([c162ee6](https://github.com/audiagentic/bigcherry/commit/c162ee6426048c9c389d08b977004884ac9fd1ff))
* **radiance:** qwen27b-tp3-capacity layout; VTP33 int8 capacity with rad0029 ([#924](https://github.com/audiagentic/bigcherry/issues/924)) ([9bbc787](https://github.com/audiagentic/bigcherry/commit/9bbc787b005119fb38b05806ada048794b45f025))
* **radiance:** qwen27b-tp3-int8-556 long-context configs, fp8 and bf16 cache ([#966](https://github.com/audiagentic/bigcherry/issues/966)) ([0897e97](https://github.com/audiagentic/bigcherry/commit/0897e973b79907a1246cb7aeeb7d6ce9f604f32d))
* **radiance:** serving configs with named variants (RSC12 slice 1) ([#962](https://github.com/audiagentic/bigcherry/issues/962)) ([a75c8ae](https://github.com/audiagentic/bigcherry/commit/a75c8ae7cc19586b81fed9109566350021661c83))
* **radiance:** the other 12 layouts as configs with parity tests (RSC12 step 4) ([#964](https://github.com/audiagentic/bigcherry/issues/964)) ([e29f631](https://github.com/audiagentic/bigcherry/commit/e29f6318f96d843cbe6d64524b16d8d51ed24b67))
* **radiance:** TP3 layout pipelines prefill from 256 rows; tp-profile lab tool; VTP31 experiments 5-7 ([#910](https://github.com/audiagentic/bigcherry/issues/910)) ([b2add42](https://github.com/audiagentic/bigcherry/commit/b2add42ba5828c3c5f428e32da8110f29fdb4b25))
* **radiance:** VTP36 fused four-piece two-shot all-reduce for TP3 (rad0031-rad0033) ([#954](https://github.com/audiagentic/bigcherry/issues/954)) ([7c41447](https://github.com/audiagentic/bigcherry/commit/7c41447f807d875beb1f528bfaf404e164898621))
* **radiance:** weighted two-shot for three-rank host decode all-reduce (rad0024) ([#908](https://github.com/audiagentic/bigcherry/issues/908)) ([95b8837](https://github.com/audiagentic/bigcherry/commit/95b8837fd3bc1eac84765d9b6ca246aa2cb4e78b))
* **release:** the radiance bundle is the engine runtime only (RSP01 phase 1) ([#1016](https://github.com/audiagentic/bigcherry/issues/1016)) ([7e55286](https://github.com/audiagentic/bigcherry/commit/7e5528663b1ae5725e932d85d35f1da52e0da59a))
* **serving:** add guarded power transaction and diagnostics ([#1040](https://github.com/audiagentic/bigcherry/issues/1040)) ([77881c9](https://github.com/audiagentic/bigcherry/commit/77881c9059783088a881129246ee1f68b124e75d))
* **serving:** rewrite RSC02 session owner and resource helpers ([#1043](https://github.com/audiagentic/bigcherry/issues/1043)) ([1c55c6d](https://github.com/audiagentic/bigcherry/commit/1c55c6dd147fff452bf0452ce66ea7cea703f414))
* **slice:** slice start records who made a worktree and why (WORKTREE.md and registry) ([#928](https://github.com/audiagentic/bigcherry/issues/928)) ([8ac34db](https://github.com/audiagentic/bigcherry/commit/8ac34db16a8eb9536b5886ab6c657860838e3b42))


### Fixes

* **bench:** keep the workload run store under results/, beside its index ([#1039](https://github.com/audiagentic/bigcherry/issues/1039)) ([4ec8775](https://github.com/audiagentic/bigcherry/commit/4ec8775beccbc20d7ec0fa8ae34d8e796b0df51a))
* **ci:** radiance release bundle - trust the packaging tooling checkout inside the build container ([#972](https://github.com/audiagentic/bigcherry/issues/972)) ([4cc7477](https://github.com/audiagentic/bigcherry/commit/4cc7477fc256317bca3a1f18cd0eb732dc183240))
* **core:** build GC owns only content-addressed recipe and build ids (WSL09) ([#1020](https://github.com/audiagentic/bigcherry/issues/1020)) ([e9517c3](https://github.com/audiagentic/bigcherry/commit/e9517c31f5d2157c53b8e36ba3161b85de4dddde))
* **core:** build GC scans only the work root owner's processes in this container (WSL09) ([#1021](https://github.com/audiagentic/bigcherry/issues/1021)) ([3e5a78c](https://github.com/audiagentic/bigcherry/commit/3e5a78c12c9f46b03aeed9137cb2f349f155161c))
* **evidence:** restore complete Radiance prototype tracked diff ([#943](https://github.com/audiagentic/bigcherry/issues/943)) ([a0186dc](https://github.com/audiagentic/bigcherry/commit/a0186dc3b425dbd940e43ec1b8e4037473d373f3))
* **lab:** rad20-profile no longer deletes every run's shared helper and engine logs ([#1029](https://github.com/audiagentic/bigcherry/issues/1029)) ([8b762e2](https://github.com/audiagentic/bigcherry/commit/8b762e2d07386f74ca4d502d102c99e59072768b))
* **launcher:** stop queues for the gpu lease to restore power settings ([#915](https://github.com/audiagentic/bigcherry/issues/915)) ([d056dfe](https://github.com/audiagentic/bigcherry/commit/d056dfe9022bedbf45ff02d1155f80e3fa2852c3))
* **patch:** promote rad0023_ar_timeline ([#988](https://github.com/audiagentic/bigcherry/issues/988)) ([2adbfee](https://github.com/audiagentic/bigcherry/commit/2adbfeeee50f8b480eb4032d9f87297e6c328503))
* **patch:** rad0002 evidence names the work root by variable, not a container path ([#931](https://github.com/audiagentic/bigcherry/issues/931)) ([192cb05](https://github.com/audiagentic/bigcherry/commit/192cb05c70345e60665ca8ddef5fa3e8f22c539a))
* **radiance:** every rank verifies rank 0's DFlash2 draft (rad0028); VTP31 experiment 13 ([#917](https://github.com/audiagentic/bigcherry/issues/917)) ([2e35061](https://github.com/audiagentic/bigcherry/commit/2e35061f26aaee0cfe5bc3f5b0d64315bd474567))
* **radiance:** plan cache key covers tuning settings; launcher --set; 5,5,6 as a setting; VTP36 DMA-lane NO-GO and TP2 ABBA ([#959](https://github.com/audiagentic/bigcherry/issues/959)) ([5b0d46a](https://github.com/audiagentic/bigcherry/commit/5b0d46a9fbf4f361266344caee0e27e2d8ca7ea9))
* **radiance:** rad0029 applies under expert_tiered, the launcher's placement ([#925](https://github.com/audiagentic/bigcherry/issues/925)) ([a86efe6](https://github.com/audiagentic/bigcherry/commit/a86efe625824b44da58017a078af55c08d2b8ccc))
* **radiance:** remeasure host pool without changing owner map ([#1058](https://github.com/audiagentic/bigcherry/issues/1058)) ([e28734f](https://github.com/audiagentic/bigcherry/commit/e28734f097fe7c0ff59415ecfe0494271a1e22a0))
* **radiance:** v2 manifest plan key covers engine tuning and every rank's card ([#960](https://github.com/audiagentic/bigcherry/issues/960)) ([a278c19](https://github.com/audiagentic/bigcherry/commit/a278c19d2aa250f2196a414565648ea67c6b5a32))
* **radiance:** verify helper VRAM release before measured admission ([#1061](https://github.com/audiagentic/bigcherry/issues/1061)) ([7c02739](https://github.com/audiagentic/bigcherry/commit/7c0273976627c339fa8f50c54543da2c1419ac2f))
* **serving:** bind heat guard to producer snapshots and engine launch ([#1067](https://github.com/audiagentic/bigcherry/issues/1067)) ([54c0169](https://github.com/audiagentic/bigcherry/commit/54c01698f9e5c7d0fec0f7b8a7f4c08ebeb98d13))
* **test:** declare new moe-remote tests in the bump gate ([#948](https://github.com/audiagentic/bigcherry/issues/948)) ([9dfa79c](https://github.com/audiagentic/bigcherry/commit/9dfa79c020b5e0fa9baac7b6a416fdf80fa8b446))
* **tests:** clean pytest executable-temp fallback on teardown ([#1023](https://github.com/audiagentic/bigcherry/issues/1023)) ([1bf1a8b](https://github.com/audiagentic/bigcherry/commit/1bf1a8bb10140806eb221cbe6ada7a80fbffe7af))


### Performance

* **radiance:** libr3 gfx1100 fp8 KV attention - direct E4M3 widening, no late K prefetch in native prefill (RAD53) ([#971](https://github.com/audiagentic/bigcherry/issues/971)) ([34e350b](https://github.com/audiagentic/bigcherry/commit/34e350b924b248d4517a5fcc2d63a99ae4f112fb))
* **radiance:** libr3 gfx1100 narrow 8-bit GEMM at ragged token counts (VTP37 3a); close RAD52 and RAD53 ([#973](https://github.com/audiagentic/bigcherry/issues/973)) ([8241798](https://github.com/audiagentic/bigcherry/commit/824179802b3222ed07e2813ca367273f30747a1b))

## [1.43.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.42.0...bc-platform-1.43.0) (2026-11-12)


### New and changed

* **radiance:** kernel tune pin as a manifest setting; TP3 all-reduce grid (rad0022) ([#904](https://github.com/audiagentic/bigcherry/issues/904)) ([94ca1a2](https://github.com/audiagentic/bigcherry/commit/94ca1a2401e9c93a3e8380acee3a37e2a9a0f434))
* **radiance:** native mixed-architecture tensor parallelism (TP3 XTX+XTX+R9700) with layouts and splits as configuration ([#863](https://github.com/audiagentic/bigcherry/issues/863)) ([d3babe2](https://github.com/audiagentic/bigcherry/commit/d3babe2b7022e4d3e70ad43d6fb093344ed6a2ba))
* **radiance:** one-shot all-reduce phase timeline (rad0023); VTP31 experiment 2 ([#907](https://github.com/audiagentic/bigcherry/issues/907)) ([d4c625a](https://github.com/audiagentic/bigcherry/commit/d4c625a8d346ba070204b762631d76af8603f991))
* **radiance:** the all-reduce grid on the int8 TP3 layout; VTP31 int8 and sweep results ([#905](https://github.com/audiagentic/bigcherry/issues/905)) ([79257a3](https://github.com/audiagentic/bigcherry/commit/79257a31e8922a2e8892927370eb1f2b1a5bb398))

## [1.42.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.41.0...bc-platform-1.42.0) (2026-11-12)


### New and changed

* **launcher:** apply configured card power settings by default when the gpu lease is held ([#895](https://github.com/audiagentic/bigcherry/issues/895)) ([9d2a59c](https://github.com/audiagentic/bigcherry/commit/9d2a59c4f6d5ce5f70c4384ab851a0d62b6b9b80))


### Fixes

* **env:** per-card power evidence is optional provenance, not a load requirement ([#893](https://github.com/audiagentic/bigcherry/issues/893)) ([58587ad](https://github.com/audiagentic/bigcherry/commit/58587ad8fb936bcaaf3bae549c13eb9efccf6cb3))

## [1.41.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.40.0...bc-platform-1.41.0) (2026-11-12)


### New and changed

* **rsc11:** switch serving to manifest v2 and delete v1 (S13) ([#891](https://github.com/audiagentic/bigcherry/issues/891)) ([5603c7b](https://github.com/audiagentic/bigcherry/commit/5603c7be5df8862023d6940f7e2d641eae981e8e))

## [1.40.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.39.0...bc-platform-1.40.0) (2026-11-11)


### New and changed

* **power:** support card-probed maximum memory clock ([#882](https://github.com/audiagentic/bigcherry/issues/882)) ([eec042d](https://github.com/audiagentic/bigcherry/commit/eec042d0a0418a03ed7cc3d6a243a4dbab8b1fa2))
* **rsc11:** publish inactive P1 native measurements ([#887](https://github.com/audiagentic/bigcherry/issues/887)) ([e31e059](https://github.com/audiagentic/bigcherry/commit/e31e05911537c0a6fdd356596ca57cb4fdf044de))
* **rsc11:** wire live placement telemetry into inactive v2 receipts (S13 receipts-b) ([#886](https://github.com/audiagentic/bigcherry/issues/886)) ([2aee5ae](https://github.com/audiagentic/bigcherry/commit/2aee5ae3b78035757b39afa9c3dd80c23f893628))

## [1.39.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.38.1...bc-platform-1.39.0) (2026-11-11)


### New and changed

* **rsc11:** stage inactive bounded runtime policy receipts ([#883](https://github.com/audiagentic/bigcherry/issues/883)) ([ff23c8a](https://github.com/audiagentic/bigcherry/commit/ff23c8a444bacdfd4504131743b23047f44e81d1))

## [1.38.1](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.38.0...bc-platform-1.38.1) (2026-11-11)


### Fixes

* **rsc11:** carry S8 evidence across runtime and kernel build bumps ([#877](https://github.com/audiagentic/bigcherry/issues/877)) ([8f07300](https://github.com/audiagentic/bigcherry/commit/8f073006635836be30c5c5380a6a0557b54a1e41))

## [1.38.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.37.0...bc-platform-1.38.0) (2026-11-11)


### New and changed

* **rsc11:** stage v2 serve supervisor CLI and qualified power gate ([#875](https://github.com/audiagentic/bigcherry/issues/875)) ([0c97cf0](https://github.com/audiagentic/bigcherry/commit/0c97cf05a6566c136a5889e8eb62d853bc2d8665))

## [1.37.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.36.0...bc-platform-1.37.0) (2026-11-11)


### New and changed

* **rsc11:** publish native live host room from bc-serve ([#872](https://github.com/audiagentic/bigcherry/issues/872)) ([1d1d151](https://github.com/audiagentic/bigcherry/commit/1d1d1517cd27cbad528c6292a57a31b1aa2b16fd))

## [1.36.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.35.0...bc-platform-1.36.0) (2026-11-11)


### New and changed

* **rsc11:** audit S8 calibration rebinds and capture hardware run files ([#870](https://github.com/audiagentic/bigcherry/issues/870)) ([35c8f5f](https://github.com/audiagentic/bigcherry/commit/35c8f5f546bce631f1efaa1e7b386922a663ec92))

## [1.35.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.34.1...bc-platform-1.35.0) (2026-11-11)


### New and changed

* **rsc11:** bind P1 measurements to qualified S8 calibration records ([#867](https://github.com/audiagentic/bigcherry/issues/867)) ([067aee8](https://github.com/audiagentic/bigcherry/commit/067aee8c0f54438c0a8d184841e52b52de3b9380))

## [1.34.1](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.34.0...bc-platform-1.34.1) (2026-11-11)


### Fixes

* **radiance:** observational RHP01 route coverage and RHP02 duplication audit ([#861](https://github.com/audiagentic/bigcherry/issues/861)) ([6d22500](https://github.com/audiagentic/bigcherry/commit/6d22500ab2e44f6f7ad138f9a6c047fdac04857e))

## [1.34.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.33.0...bc-platform-1.34.0) (2026-11-11)


### New and changed

* **rsc11:** inactive native measured inputs and strict S11 consumer (S13 P1) ([#862](https://github.com/audiagentic/bigcherry/issues/862)) ([14d4886](https://github.com/audiagentic/bigcherry/commit/14d488673ecde9b8679358f1d1690893732b5523))

## [1.33.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.32.0...bc-platform-1.33.0) (2026-11-11)


### New and changed

* **rsc11:** stage S13 P3 v2 serving start/stop adapters ([#857](https://github.com/audiagentic/bigcherry/issues/857)) ([fcd5b59](https://github.com/audiagentic/bigcherry/commit/fcd5b596ad273159cd81aba2c0b6b238b8c16fae))

## [1.32.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.31.0...bc-platform-1.32.0) (2026-11-11)


### New and changed

* **rsc11:** S13 P2 scoped calibration record store and emitter ([#855](https://github.com/audiagentic/bigcherry/issues/855)) ([3008f5e](https://github.com/audiagentic/bigcherry/commit/3008f5e5f55f8b42a4d9d291507c12adfa585130))

## [1.31.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.30.0...bc-platform-1.31.0) (2026-11-11)


### New and changed

* **rsc11:** implement inactive v2 S10 serving resolver ([#850](https://github.com/audiagentic/bigcherry/issues/850)) ([34b9ae1](https://github.com/audiagentic/bigcherry/commit/34b9ae149a9acad3ca43052c67573fd76ece8a61))


### Fixes

* **launcher:** treat a lab experiment manifest as explicit live-policy off ([#851](https://github.com/audiagentic/bigcherry/issues/851)) ([7147cbc](https://github.com/audiagentic/bigcherry/commit/7147cbc2b18ed4c0b3db82ade09251f02d34b1be))

## [1.30.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.29.0...bc-platform-1.30.0) (2026-11-11)


### New and changed

* **rsc11:** resolve measured v2 resources and handoff calibrations (S8) ([#847](https://github.com/audiagentic/bigcherry/issues/847)) ([b5f73b8](https://github.com/audiagentic/bigcherry/commit/b5f73b8f57cf8196e189a77f3da4e779fd1d6be6))

## [1.29.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.28.0...bc-platform-1.29.0) (2026-11-11)


### New and changed

* **bench:** standardise serving workloads and index historical results ([#839](https://github.com/audiagentic/bigcherry/issues/839)) ([cdb7198](https://github.com/audiagentic/bigcherry/commit/cdb719878ea61a4df45d11ccb28113e0b5c6c83d))
* **lab:** launcher --num-spec N for MTP depth sweeps (ENG02) ([#809](https://github.com/audiagentic/bigcherry/issues/809)) ([637146e](https://github.com/audiagentic/bigcherry/commit/637146e100de8c2ccd26db23916764704c70fa76))
* **power:** bind supervisor transaction and receipts to v2 power plan ([#831](https://github.com/audiagentic/bigcherry/issues/831)) ([93d02fa](https://github.com/audiagentic/bigcherry/commit/93d02fabeb505ef204eb0ed76b0d79d15347a44b))
* **power:** GPU capability probe from each card's OverDrive table (PWR07 slice 2) ([#812](https://github.com/audiagentic/bigcherry/issues/812)) ([9271259](https://github.com/audiagentic/bigcherry/commit/92712595e9e773ccf3a54fa2f40ace9cba5a8316))
* **power:** gpu-power through the transaction; launcher stops on a failed power request (PWR09 slice 2) ([#816](https://github.com/audiagentic/bigcherry/issues/816)) ([2227370](https://github.com/audiagentic/bigcherry/commit/22273703ff0c24facc004b0550c3e79f10a89985))
* **power:** observe-first named power profiles (PWR08) ([#824](https://github.com/audiagentic/bigcherry/issues/824)) ([146e542](https://github.com/audiagentic/bigcherry/commit/146e5423850a2fa3edc4cdf8870da4299ecaf46c))
* **power:** portable read-only CPU power probe (PWR07 slice 1) ([#810](https://github.com/audiagentic/bigcherry/issues/810)) ([6d05a39](https://github.com/audiagentic/bigcherry/commit/6d05a397d77334b4be4add4a5bcb012efdfeba9c))
* **power:** resolve observed per-BDF power plan with qualification gates ([#825](https://github.com/audiagentic/bigcherry/issues/825)) ([8c3aa89](https://github.com/audiagentic/bigcherry/commit/8c3aa895a83585e2ae6a108cfdbc3e11db091774))
* **power:** transactional GPU power core and durable receipts (PWR09 slice 1) ([#815](https://github.com/audiagentic/bigcherry/issues/815)) ([d1235b8](https://github.com/audiagentic/bigcherry/commit/d1235b8752659d899b362c11b1c0b7af7ef23350))
* **pwr06:** detect GFX12 loaded-idle GFXOFF from paired sysfs windows ([#841](https://github.com/audiagentic/bigcherry/issues/841)) ([76f0dca](https://github.com/audiagentic/bigcherry/commit/76f0dca3b4033e975e92bb36aa65cbc036b939c4))
* **radiance:** the tensor-parallel XTX layouts serve bf16 hyper-connection mixing matrices (RAD49) ([#779](https://github.com/audiagentic/bigcherry/issues/779)) ([d77c4f3](https://github.com/audiagentic/bigcherry/commit/d77c4f3be1c88b54aaed8090281e7da6de7d0265))
* **rhp20:** prepare forced tail-migration acceptance runs ([#843](https://github.com/audiagentic/bigcherry/issues/843)) ([76a96a3](https://github.com/audiagentic/bigcherry/commit/76a96a37e9d7aab85f4794f76a737932fd97a112))
* **rsc03:** prepare derived v2 serving resource budgets ([#821](https://github.com/audiagentic/bigcherry/issues/821)) ([e3298ee](https://github.com/audiagentic/bigcherry/commit/e3298eea5b35b6527acde4e31ab22e457cfc3902))
* **rsc11:** derive measured serving plans and refit room refusals ([#840](https://github.com/audiagentic/bigcherry/issues/840)) ([c625a9b](https://github.com/audiagentic/bigcherry/commit/c625a9b8805695de11a234987491a2f0725aefd5))
* **rsc11:** scaffold inactive serving manifest v2 registry and codecs (S9) ([#845](https://github.com/audiagentic/bigcherry/issues/845)) ([1a3d95c](https://github.com/audiagentic/bigcherry/commit/1a3d95c35dc6380a274a54938bb812d8a353714a))
* **rsc11:** structured pre-weight engine admission refusals (S5) ([#844](https://github.com/audiagentic/bigcherry/issues/844)) ([3609903](https://github.com/audiagentic/bigcherry/commit/3609903a6b69bb2c1ce10d77f62c362c1419e683))
* **serving:** scaffold Python serve supervisor with fault-injected lifecycle tests ([#820](https://github.com/audiagentic/bigcherry/issues/820)) ([57ae41b](https://github.com/audiagentic/bigcherry/commit/57ae41b0faecea4ded8ff1574963e2f924418b3a))
* **serving:** use bc-serve KFD/PCI inventory for Python layouts ([#817](https://github.com/audiagentic/bigcherry/issues/817)) ([ae5aa0f](https://github.com/audiagentic/bigcherry/commit/ae5aa0f530bec79837f5d763af8e065f7ce7c52b))


### Fixes

* **benchmark:** a serving arm's set takes flat arrays (memory.helper_budgets_mib) ([#791](https://github.com/audiagentic/bigcherry/issues/791)) ([ad44f7c](https://github.com/audiagentic/bigcherry/commit/ad44f7c65f32b7ec482ee4eea8da5fa644f3e2a9))
* **lab:** launcher heat histogram period defaults to 1 s for the live placement policy (RHP18) ([#802](https://github.com/audiagentic/bigcherry/issues/802)) ([6b86750](https://github.com/audiagentic/bigcherry/commit/6b86750be7e940cd92b00e6c9581f66019881d3e))
* **lab:** the Flash-Next launcher's --budget reaches the helpers' manifest ([#789](https://github.com/audiagentic/bigcherry/issues/789)) ([e82725e](https://github.com/audiagentic/bigcherry/commit/e82725eafb82aba505b9d4e3cf986f017009bb91))
* **lab:** the Flash-Next launcher's MTP replay check skips a --profile-ops launch (per-op timing records no pass) ([#782](https://github.com/audiagentic/bigcherry/issues/782)) ([e7e3074](https://github.com/audiagentic/bigcherry/commit/e7e3074af86bb190c7a6ef60f2fa0fc808d5f096))
* **moe-remote:** calibration report lines end in a real newline (RHP19) ([#801](https://github.com/audiagentic/bigcherry/issues/801)) ([7ac3a7b](https://github.com/audiagentic/bigcherry/commit/7ac3a7badd0a22bac314f868fa0fea8107c5a14f))
* **radiance:** consume typed manifest for engine R3 configuration (RSC11 S1) ([#818](https://github.com/audiagentic/bigcherry/issues/818)) ([6c7cd43](https://github.com/audiagentic/bigcherry/commit/6c7cd43ef566009f53b8c6c73ece3a1b207f9ea0))
* **rhp18:** fail closed on unverified live placement state ([#827](https://github.com/audiagentic/bigcherry/issues/827)) ([96b34fb](https://github.com/audiagentic/bigcherry/commit/96b34fbc723b348c13361438f5843660426e0509))
* **rhp19:** bound adaptive drift growth by measured workload ([#836](https://github.com/audiagentic/bigcherry/issues/836)) ([a2cb88f](https://github.com/audiagentic/bigcherry/commit/a2cb88ff73d5b2da932377c84d57de709d3cdf64))
* **rhp19:** bound calibration and validate complete records ([#828](https://github.com/audiagentic/bigcherry/issues/828)) ([b6327e0](https://github.com/audiagentic/bigcherry/commit/b6327e0b1850f11d8a8f8df04aaae39c6460e087))
* **rhp19:** bound calibration using measured helper drift horizon ([#833](https://github.com/audiagentic/bigcherry/issues/833)) ([0b937f6](https://github.com/audiagentic/bigcherry/commit/0b937f641f47f6e9851eefdfebfd0591eb8624f2))
* **rhp20:** reject unsupported live-policy helper topology ([#830](https://github.com/audiagentic/bigcherry/issues/830)) ([780bc2d](https://github.com/audiagentic/bigcherry/commit/780bc2d39b7b095ea2beb281a95aac120f66ff41))
* **serving:** no live placement policy on helper arrangements the planner is not built for (RHP20) ([#805](https://github.com/audiagentic/bigcherry/issues/805)) ([61a8cf3](https://github.com/audiagentic/bigcherry/commit/61a8cf36d46e1afac2ea3c5f1026e7cbd98cdfba))
* **serving:** say why a start has no live placement policy (RHP18) ([#804](https://github.com/audiagentic/bigcherry/issues/804)) ([3a15d2c](https://github.com/audiagentic/bigcherry/commit/3a15d2c68f0ed27ef79ac8b4e80fd4398f6c7f14))


### Performance

* **lab:** host-link-duplex benchmark of duplex transfers and compute contention (HL01) ([#795](https://github.com/audiagentic/bigcherry/issues/795)) ([7349d89](https://github.com/audiagentic/bigcherry/commit/7349d892f41de9f39c104ed74286cbb513ba3de5))
* **moe-remote:** tail quad kernel decodes W4 in registers and uses v_add_f32_dpp (TK01/TK02) ([#794](https://github.com/audiagentic/bigcherry/issues/794)) ([2602d69](https://github.com/audiagentic/bigcherry/commit/2602d6970ab917444c542ae4695e2f728006ec52))
* **moe-remote:** tail quad kernel widens E4M3 activations to fp16 two codes at a time (TK04) ([#797](https://github.com/audiagentic/bigcherry/issues/797)) ([9bd5d6f](https://github.com/audiagentic/bigcherry/commit/9bd5d6f2a086f8447a1ca45fb826ff957e65bbf2))

## [1.28.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.27.0...bc-platform-1.28.0) (2026-11-09)


### New and changed

* **moe-remote:** helper rows join the fused MoE gather + reducing hc write at decode-sized steps (RAD49) ([#777](https://github.com/audiagentic/bigcherry/issues/777)) ([2465b38](https://github.com/audiagentic/bigcherry/commit/2465b383ca35a0975d1de3fe02d4f35091fe1a3f))


### Fixes

* **benchmark:** quality runs take any number of arms; layout arms bring their own model and cards ([#774](https://github.com/audiagentic/bigcherry/issues/774)) ([fa2416f](https://github.com/audiagentic/bigcherry/commit/fa2416f676079402540cd520f68ff02f4e6bf500))
* **lab:** r3-arbench prints each case's progress (a hang names its case) ([#776](https://github.com/audiagentic/bigcherry/issues/776)) ([b1f9ba9](https://github.com/audiagentic/bigcherry/commit/b1f9ba9f91bc961aafd56cd8957118afeeb78702))

## [1.27.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.26.0...bc-platform-1.27.0) (2026-11-08)


### New and changed

* **moe-remote:** full-width-once helper rows and N helpers behind a TP engine (protocol v25, flashnext-tp2xtx) ([#771](https://github.com/audiagentic/bigcherry/issues/771)) ([a139d29](https://github.com/audiagentic/bigcherry/commit/a139d293c620b4db93c544df6ee2b6ae4943979e))
* **radiance:** a tensor-parallel engine with its remote-MoE helper (flashnext-tp2xtx-r9700) ([#770](https://github.com/audiagentic/bigcherry/issues/770)) ([6f7de47](https://github.com/audiagentic/bigcherry/commit/6f7de471ae874d5339648aca02c9e53ebf732e5a))
* **release:** bump radiance to an untagged commit; its version is the one upstream declares there ([#762](https://github.com/audiagentic/bigcherry/issues/762)) ([2993540](https://github.com/audiagentic/bigcherry/commit/299354049564907700e3e8739ad475e28f3338d4))


### Fixes

* **build:** the build plan id covers the repository files components read outside their directories ([#763](https://github.com/audiagentic/bigcherry/issues/763)) ([aaa923b](https://github.com/audiagentic/bigcherry/commit/aaa923bceddf5619c67aabbb3d7be0d4e8903d6f))
* **ci:** layouts.toml and archs.toml changes run the radiance build (declared build inputs) ([#764](https://github.com/audiagentic/bigcherry/issues/764)) ([06516c0](https://github.com/audiagentic/bigcherry/commit/06516c0acfd2494c78b9a96ba7b6b3c077146b94))
* **launcher:** say at once when the helpers are up but the hand-off segment is missing; name the errno when the engine cannot open it ([#772](https://github.com/audiagentic/bigcherry/issues/772)) ([9cadcd2](https://github.com/audiagentic/bigcherry/commit/9cadcd2d50329d1640a9caf2b06c35f2d6d1218e))
* **release:** pin-bump commits a commit pin's release record under its 12-hex key ([#767](https://github.com/audiagentic/bigcherry/issues/767)) ([e1993a6](https://github.com/audiagentic/bigcherry/commit/e1993a632bf6aa0a3722f87b60a94c46e70a4f88))

## [1.26.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.25.0...bc-platform-1.26.0) (2026-11-08)


### New and changed

* **launcher:** every layout starts from its measured manifest, and the launcher exports no setting ([#759](https://github.com/audiagentic/bigcherry/issues/759)) ([969b446](https://github.com/audiagentic/bigcherry/commit/969b446454f47663ca1aa3cabd4e79d0abdd3529))

## [1.25.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.24.0...bc-platform-1.25.0) (2026-11-08)


### New and changed

* **release:** patch-promote releases radiance without waiting for a lab-staged bundle; CI bundles the published release ([#747](https://github.com/audiagentic/bigcherry/issues/747)) ([028f049](https://github.com/audiagentic/bigcherry/commit/028f049d9f5039b20ebfbdaf1fb330d9a7ec503e))
* **release:** the bundle workflow prunes bundles beyond the newest 10 distinct runtimes (report-only until enabled) ([#755](https://github.com/audiagentic/bigcherry/issues/755)) ([80a1a95](https://github.com/audiagentic/bigcherry/commit/80a1a95be8e6680c45546eb8b626d3889c852007))

## [1.24.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.23.0...bc-platform-1.24.0) (2026-11-08)


### New and changed

* **release:** a published bc-radiance release gets its runtime bundle from CI ([#751](https://github.com/audiagentic/bigcherry/issues/751)) ([5712e04](https://github.com/audiagentic/bigcherry/commit/5712e04aaebec87f29cf1b1c12ea7c4e0d32a88a))


### Fixes

* **campaign:** a build restored from a release bundle needs no CMake cache or source slice ([#752](https://github.com/audiagentic/bigcherry/issues/752)) ([8289f2a](https://github.com/audiagentic/bigcherry/commit/8289f2aa27e279ceb7e9a525e7b626250118693a))
* **lab:** parity gates the 8-session decode step on the cold round only; confirm a compare failure with a same-session A/B ([#754](https://github.com/audiagentic/bigcherry/issues/754)) ([0635e34](https://github.com/audiagentic/bigcherry/commit/0635e34423e35e34d68e8d0d795a64e19207e142))

## [1.23.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.22.0...bc-platform-1.23.0) (2026-11-08)


### New and changed

* **radiance:** n-gram and engine-side hand-off settings leave the environment (contract amendment 16) ([#736](https://github.com/audiagentic/bigcherry/issues/736)) ([b748873](https://github.com/audiagentic/bigcherry/commit/b74887322b042849627f12750cf2a66dc29de944))
* **radiance:** paced forced churn (spec.experiment.placement.forced.pace_requests, contract amendment 15) ([#733](https://github.com/audiagentic/bigcherry/issues/733)) ([30c7752](https://github.com/audiagentic/bigcherry/commit/30c775265cf2098d23ce16970ce13995d4eb83e8))
* **release:** CI packs and verifies the radiance runtime bundle; a manual workflow attaches it to a release ([#743](https://github.com/audiagentic/bigcherry/issues/743)) ([cc7e116](https://github.com/audiagentic/bigcherry/commit/cc7e116d5cb217abcdad82a921dae1f81362facd))
* **release:** release-install verifies and installs a CI-built release bundle without a committed record ([#744](https://github.com/audiagentic/bigcherry/issues/744)) ([b53632b](https://github.com/audiagentic/bigcherry/commit/b53632bc1cb41fd02f8927c84db2c1a0e6a50d80))
* **release:** the runtime bundle is named bigcherryrad and says it is BigCherry's build of radiance ([#748](https://github.com/audiagentic/bigcherry/issues/748)) ([8c988c1](https://github.com/audiagentic/bigcherry/commit/8c988c172ae8fd3bfd139223ee2eff6353c6b116))
* **serving:** the patch and diagnostic-build switches are spec.experiment.engine fields (contract amendment 17) ([#738](https://github.com/audiagentic/bigcherry/issues/738)) ([d5d149b](https://github.com/audiagentic/bigcherry/commit/d5d149b4441ec27ee087b3ecd60663cade18e977))


### Fixes

* **build:** libr3/libr2 unit cuids do not depend on the build directory, so their compiles hit ccache; radiance build triggers match its inputs ([#740](https://github.com/audiagentic/bigcherry/issues/740)) ([b96f1c1](https://github.com/audiagentic/bigcherry/commit/b96f1c11c9ea11c648cd36720255c94c54268273))
* **hygiene:** scan for the container's own paths, and make the pre-commit hook executable ([#737](https://github.com/audiagentic/bigcherry/issues/737)) ([7eaacee](https://github.com/audiagentic/bigcherry/commit/7eaacee17c82decf1e26afb1d20a74febfc8b02c))
* **release:** the bundle workflow passes --engine radiance to release-bundle ([#749](https://github.com/audiagentic/bigcherry/issues/749)) ([5f0db17](https://github.com/audiagentic/bigcherry/commit/5f0db17028c300739033188fa5f00d620d492ac9))
* **release:** the bundle workflow runs its tooling from its own commit, not from the tag being bundled ([#746](https://github.com/audiagentic/bigcherry/issues/746)) ([cdc26da](https://github.com/audiagentic/bigcherry/commit/cdc26da2c90e2930c1af9bf53943986ccf43201c))
* **release:** the runtime bundle carries the build metadata the launcher and campaign tools read ([#750](https://github.com/audiagentic/bigcherry/issues/750)) ([ca35ecf](https://github.com/audiagentic/bigcherry/commit/ca35ecfff0251133dc2fecc1bbc0d89e3af6261d))
* **tests:** the bump-gate failure test no longer assumes moe-remote is the first failing component ([#745](https://github.com/audiagentic/bigcherry/issues/745)) ([c108e5b](https://github.com/audiagentic/bigcherry/commit/c108e5b4b2e93c5f0c2a7c4ff6545edf6d07ce3e))

## [1.22.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.21.0...bc-platform-1.22.0) (2026-11-07)


### New and changed

* **serving:** kernel switches are manifest fields the engine applies at start (contract amendment 14) ([#728](https://github.com/audiagentic/bigcherry/issues/728)) ([a77426d](https://github.com/audiagentic/bigcherry/commit/a77426dc1efd078a3db97c8bd990af61e8407301))

## [1.21.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.20.1...bc-platform-1.21.0) (2026-11-07)


### New and changed

* **lab:** Flash-Next bump parity harness (measure, baseline, compare) ([#726](https://github.com/audiagentic/bigcherry/issues/726)) ([40b6721](https://github.com/audiagentic/bigcherry/commit/40b6721232a88444c8037567d1d7df56b75bac0c))
* **patch:** promote rad0009_serving_manifest ([#716](https://github.com/audiagentic/bigcherry/issues/716)) ([07ce540](https://github.com/audiagentic/bigcherry/commit/07ce5401b5ed371b8b50e1b3207dfa1bd5c2e542))
* **patch:** promote rad0009_serving_manifest ([#725](https://github.com/audiagentic/bigcherry/issues/725)) ([159a1c9](https://github.com/audiagentic/bigcherry/commit/159a1c9bb20f4b8f56a30376fc2f129dc52c1e1d))
* **patch:** validation evidence is not invalidated by code, digest or pin changes ([#723](https://github.com/audiagentic/bigcherry/issues/723)) ([16b017f](https://github.com/audiagentic/bigcherry/commit/16b017fc715a8d35f3f6eb7a187ca602cc41a1f3))
* **radiance:** KL runs start from a serving manifest (rad0009 requalification) ([#711](https://github.com/audiagentic/bigcherry/issues/711)) ([05ab5b1](https://github.com/audiagentic/bigcherry/commit/05ab5b17121a53cf18d6b9aa69a4ff43d2f334e8))
* **radiance:** the engine takes its hand-off and route-histogram settings from the manifest; KL-only arms start with drafting off ([#714](https://github.com/audiagentic/bigcherry/issues/714)) ([b58adac](https://github.com/audiagentic/bigcherry/commit/b58adaca526b103577c7a311daa1b4bd14d11de1))
* **radiance:** the engine takes skip_owned from the manifest (rad0009 demoted for requalification) ([#720](https://github.com/audiagentic/bigcherry/issues/720)) ([c92976d](https://github.com/audiagentic/bigcherry/commit/c92976ddc05ffba7f7561164545fdbdb9cb9d851))


### Fixes

* **bench:** stream-bench sizes its prompt in tokens, measured against the server's tokenizer ([#721](https://github.com/audiagentic/bigcherry/issues/721)) ([56ef018](https://github.com/audiagentic/bigcherry/commit/56ef018e6387969b864733c8dda354a0e1eaa273))
* **radiance:** forced churn opens on the first completed lane request, not publish_sequence ([#724](https://github.com/audiagentic/bigcherry/issues/724)) ([41b55cc](https://github.com/audiagentic/bigcherry/commit/41b55ccd50174405597bb1dba583175ed7dbca5e))
* **radiance:** forced placement churn waits for the engine's first published request ([#718](https://github.com/audiagentic/bigcherry/issues/718)) ([23d0ef4](https://github.com/audiagentic/bigcherry/commit/23d0ef44c89aec0540b9883de5b74d41416db78c))
* **radiance:** live-policy margin is the sampling error over one drift half-life of heat, so the derived gate can open ([#708](https://github.com/audiagentic/bigcherry/issues/708)) ([c86cf66](https://github.com/audiagentic/bigcherry/commit/c86cf66b5a3e13309666ba8241caac4e5216ece8))

## [1.20.1](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.20.0...bc-platform-1.20.1) (2026-11-07)


### Fixes

* **build:** local builds hit ccache: the stable-path slot sets what CI sets (base dir, no hash dir, content check, work-root cache) ([#704](https://github.com/audiagentic/bigcherry/issues/704)) ([4c40c11](https://github.com/audiagentic/bigcherry/commit/4c40c1183e678b4e1a54c359bf8d62beb18aa6de))

## [1.20.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.19.0...bc-platform-1.20.0) (2026-11-07)


### New and changed

* **patch:** promote rad0013_mtp_pass_replay ([#702](https://github.com/audiagentic/bigcherry/issues/702)) ([57b87c0](https://github.com/audiagentic/bigcherry/commit/57b87c093d677b96e8faa78c057320523421e1dd))
* **serving:** manifest fields for 80 more engine options (contract amendment 13) ([#700](https://github.com/audiagentic/bigcherry/issues/700)) ([e097088](https://github.com/audiagentic/bigcherry/commit/e0970887e18d76830c92032f3916c11398b5e0f4))

## [1.19.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.18.1...bc-platform-1.19.0) (2026-11-07)


### New and changed

* **radiance:** campaign arms start from a serving manifest ([#692](https://github.com/audiagentic/bigcherry/issues/692)) ([7eb8664](https://github.com/audiagentic/bigcherry/commit/7eb8664105ec62f940424b94dc97b40379aa968b))


### Fixes

* **radiance:** rad0013 restores MTP draft/verify pass replay lost in v1.17 (~2% decode step), with a start guard ([#699](https://github.com/audiagentic/bigcherry/issues/699)) ([0976fa8](https://github.com/audiagentic/bigcherry/commit/0976fa82d12bf9d8efd4cc1b91713b19036f4a31))

## [1.18.1](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.18.0...bc-platform-1.18.1) (2026-11-07)


### Fixes

* **rhp16:** arm calibration deadlines only on measurable evidence ([#695](https://github.com/audiagentic/bigcherry/issues/695)) ([8f37034](https://github.com/audiagentic/bigcherry/commit/8f37034d634300ecf528db4b8c74937986f799a1))

## [1.18.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.17.0...bc-platform-1.18.0) (2026-11-07)


### New and changed

* **radiance:** RHP16 step 5, the live placement policy derives every setting from calibration (off until a layout is calibrated) ([#693](https://github.com/audiagentic/bigcherry/issues/693)) ([52c48e1](https://github.com/audiagentic/bigcherry/commit/52c48e1da291c2c47478146b054157cebbaefbe6))


### Fixes

* **radiance:** bc-serve writes engine-only manifests for dense models ([#691](https://github.com/audiagentic/bigcherry/issues/691)) ([11e5078](https://github.com/audiagentic/bigcherry/commit/11e50786e6a8defb77c896b15ab9fe562959f4d5))

## [1.17.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.16.0...bc-platform-1.17.0) (2026-11-06)


### New and changed

* **serving:** engine-only layouts; resolver reads layouts.toml; contract amendment 12 (RSC11 A2) ([#683](https://github.com/audiagentic/bigcherry/issues/683)) ([f115420](https://github.com/audiagentic/bigcherry/commit/f115420b7669bbe4e861dbd629e3e43f0ea0d837))


### Fixes

* **radiance:** component tests run their assertions ([#688](https://github.com/audiagentic/bigcherry/issues/688)) ([8faeb6a](https://github.com/audiagentic/bigcherry/commit/8faeb6ab95151d30cac1ff2bb42428800a2e10f5))

## [1.16.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.15.1...bc-platform-1.16.0) (2026-11-06)


### New and changed

* **radiance:** RHP16 step 4, helper calibration records and the lab --calibrate run ([#682](https://github.com/audiagentic/bigcherry/issues/682)) ([a43c2cd](https://github.com/audiagentic/bigcherry/commit/a43c2cda93312bc3a079342b5938ddae442af642))
* **serving:** --set keys for tp_wire, no_prefix_cache and gpu headroom; manifest operator guide (RSC11 A1) ([#677](https://github.com/audiagentic/bigcherry/issues/677)) ([666a9fc](https://github.com/audiagentic/bigcherry/commit/666a9fc2d11861f470c71ed8babef4ad56eb143b))

## [1.15.1](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.15.0...bc-platform-1.15.1) (2026-11-06)


### Fixes

* **release:** patch-promote keeps the README layout and refreshes the generated docs ([#669](https://github.com/audiagentic/bigcherry/issues/669)) ([3ad2b8a](https://github.com/audiagentic/bigcherry/commit/3ad2b8a609592fc895abd566ff579954061429b0))

## [1.15.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.14.0...bc-platform-1.15.0) (2026-11-06)


### New and changed

* **build:** stable compile paths so ccache hits across build ids ([#661](https://github.com/audiagentic/bigcherry/issues/661)) ([54ecaa6](https://github.com/audiagentic/bigcherry/commit/54ecaa6b4c12e9a2647950c874d9c58f4b81bff5))
* **patch:** evidence carries through audited re-anchors; nine llama.cpp records from historical evidence ([#670](https://github.com/audiagentic/bigcherry/issues/670)) ([7fac72a](https://github.com/audiagentic/bigcherry/commit/7fac72a3c23b2fc880d301ba0b4f22b355415df0))
* **radiance:** RHP16 step 3, bc-serve derives the live placement policy from calibration records ([#666](https://github.com/audiagentic/bigcherry/issues/666)) ([7cf2592](https://github.com/audiagentic/bigcherry/commit/7cf259297b385e4fa9cdff9504799c1254fb46e5))


### Fixes

* **tests:** bump-gate component configure expects the bc-ccache launcher ([#675](https://github.com/audiagentic/bigcherry/issues/675)) ([263e145](https://github.com/audiagentic/bigcherry/commit/263e145d0283273ba6b3abd8a4d72fec106ee8c1))

## [1.14.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.13.0...bc-platform-1.14.0) (2026-11-05)


### New and changed

* **patch:** promote rad0009_serving_manifest, rad0011_plan_memory ([#663](https://github.com/audiagentic/bigcherry/issues/663)) ([d610837](https://github.com/audiagentic/bigcherry/commit/d610837b304f1193d2f36c05051def91b5e2478d))

## [1.13.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.12.1...bc-platform-1.13.0) (2026-11-05)


### New and changed

* **release:** release-install and launcher --release, serve from a verified release bundle ([#664](https://github.com/audiagentic/bigcherry/issues/664)) ([177f4fd](https://github.com/audiagentic/bigcherry/commit/177f4fd26750c3cfe958ce9f8eb9856f35f151db))

## [1.12.1](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.12.0...bc-platform-1.12.1) (2026-11-05)


### Fixes

* **release:** the checked-in main ruleset names ci-pass, so pin-release waits for it before merging ([#659](https://github.com/audiagentic/bigcherry/issues/659)) ([dc9a81f](https://github.com/audiagentic/bigcherry/commit/dc9a81faeb3fbbcb3a0f87dedd2de01ae1c95507))

## [1.12.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.11.0...bc-platform-1.12.0) (2026-11-05)


### New and changed

* **serving:** bc-serve refuses to run against a ROCm SDK other than the one its build recorded (BRVP06 item 5) ([#652](https://github.com/audiagentic/bigcherry/issues/652)) ([8b8e2fe](https://github.com/audiagentic/bigcherry/commit/8b8e2fee789ae240e9de44abf6e6a7fb19995486))
* **serving:** the engine starts from its measured manifest and admits its plan; contract amendment 11 (RSC08 S3) ([#651](https://github.com/audiagentic/bigcherry/issues/651)) ([d64b655](https://github.com/audiagentic/bigcherry/commit/d64b655dc9913fcfa5b6e64b259bc3812d1ef12e))

## [1.11.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.10.0...bc-platform-1.11.0) (2026-11-05)


### New and changed

* **build:** per-engine patch evidence gate before materialisation, pin-bump re-audit ([#649](https://github.com/audiagentic/bigcherry/issues/649)) ([3cb5adb](https://github.com/audiagentic/bigcherry/commit/3cb5adb5b3c5a07a7b18726689f1256a72610786))

## [1.10.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.9.0...bc-platform-1.10.0) (2026-11-05)


### New and changed

* **radiance:** helpers read their whole configuration from the serving manifest (RSC06, contract amendment 10) ([#633](https://github.com/audiagentic/bigcherry/issues/633)) ([9d5d0b8](https://github.com/audiagentic/bigcherry/commit/9d5d0b8081a1a60c2c2337d65c5b7d0d871d6788))

## [1.9.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.8.0...bc-platform-1.9.0) (2026-11-05)


### New and changed

* **tools:** pin-triage and a simpler pin-bump orchestrator ([#629](https://github.com/audiagentic/bigcherry/issues/629)) ([d0521e3](https://github.com/audiagentic/bigcherry/commit/d0521e33c5514c583cc9a8eca786c46ed7e3c2f5))

## [1.8.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.7.0...bc-platform-1.8.0) (2026-11-05)


### New and changed

* **bench:** accept-bench, draft acceptance by prompt kind with RAD23's five prompts at temperature 0, prompt and text digests recorded ([#638](https://github.com/audiagentic/bigcherry/issues/638)) ([5daded0](https://github.com/audiagentic/bigcherry/commit/5daded02860b3b80c06b37157dc4565b9411ce15))
* **patch:** a profile-evidence record carries forward across pin bumps when only the pin differs; rad0008 gets its promotion record from the evidence on hand ([#642](https://github.com/audiagentic/bigcherry/issues/642)) ([f2c2e2c](https://github.com/audiagentic/bigcherry/commit/f2c2e2c53c5339298667c92ebc775ba099a35338))

## [1.7.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.6.0...bc-platform-1.7.0) (2026-11-05)


### New and changed

* **radiance:** rad0009 reads the v1 manifest through the shared reader; the interim manifest format and bc-serve's own plan measurement are deleted (RSC08 S2b) ([#588](https://github.com/audiagentic/bigcherry/issues/588)) ([ef0579f](https://github.com/audiagentic/bigcherry/commit/ef0579fd48429c6ae37200056d5cec7c3c9ab9cf))
* **tools:** build system writes persistent per-run and per-stage logs with a summary; failures name the exact log (BRBC04) ([#574](https://github.com/audiagentic/bigcherry/issues/574)) ([dfb5e51](https://github.com/audiagentic/bigcherry/commit/dfb5e51397eabb72b33f245a9a9f3a5aa989d2e1))

## [1.6.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.5.0...bc-platform-1.6.0) (2026-11-05)


### New and changed

* **radiance:** RHP16 - offline replay of the live placement policy over a recorded heat series ([#620](https://github.com/audiagentic/bigcherry/issues/620)) ([6f45c66](https://github.com/audiagentic/bigcherry/commit/6f45c668ccf738bcc68049da703b9cfa29ce207a))
* **tools:** pin-bump resumes without arguments, commits its own records before the lane build, keeps the vendored tree on target ([#625](https://github.com/audiagentic/bigcherry/issues/625)) ([75a4f0f](https://github.com/audiagentic/bigcherry/commit/75a4f0f61510ec5944d4f6891a715baef8a1e019))


### Fixes

* **ci:** key the engine layer on every component source so a layer set is restored whole or not at all ([#622](https://github.com/audiagentic/bigcherry/issues/622)) ([7827c1a](https://github.com/audiagentic/bigcherry/commit/7827c1a691326c9320d2f3db71e7b992ac4d819b))

## [1.5.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.4.0...bc-platform-1.5.0) (2026-11-05)


### New and changed

* **build:** every build names a ROCm stack; SDK recorded, hashed, bound to CI image and launcher (BRVP06) ([#611](https://github.com/audiagentic/bigcherry/issues/611)) ([131c2b1](https://github.com/audiagentic/bigcherry/commit/131c2b1fe77e3cc15560e883cb6faa2ef9f8f875))
* **radiance:** live expert placement policy (RHP slices H, I, J): target map = the static placer's plan for the live heat ([#597](https://github.com/audiagentic/bigcherry/issues/597)) ([4d3c217](https://github.com/audiagentic/bigcherry/commit/4d3c2178ea78faf6070ed60b9abc20959d23d072))
* **radiance:** RHP16 step 2 - the live policy measures transaction time and bandwidth, update gaps, hot-set drift and sampling error (no setting derived yet) ([#619](https://github.com/audiagentic/bigcherry/issues/619)) ([8acb6d8](https://github.com/audiagentic/bigcherry/commit/8acb6d884848b4c09e7fb6774b2f58a34d0fcf40))


### Fixes

* **ci:** pass the compiler image digest into the prebuilt layer export ([#602](https://github.com/audiagentic/bigcherry/issues/602)) ([576d854](https://github.com/audiagentic/bigcherry/commit/576d8542ab8a4c0d4f8f0f8fa4a95ed9f9b19abd))
* **ci:** store the engine layer's source-tree link relative so prebuilt restore works ([#604](https://github.com/audiagentic/bigcherry/issues/604)) ([53a8969](https://github.com/audiagentic/bigcherry/commit/53a8969c53131853e131cb0b083f7fd496febf23))
* **radiance:** RHP16 - measure hot-set drift on per-interval counts, not on the heat the half-life decays; record the first measured values ([#621](https://github.com/audiagentic/bigcherry/issues/621)) ([18579f7](https://github.com/audiagentic/bigcherry/commit/18579f7396fc1cf3bbbe1b873c14f0499c750971))


### Performance

* **radiance:** RAD48 - native gfx11 int8 prefill tile (27B INT8 prefill GEMM 3.1x) ([#601](https://github.com/audiagentic/bigcherry/issues/601)) ([424a6e4](https://github.com/audiagentic/bigcherry/commit/424a6e47eb8462f1b6742d4f2964b817f84842e7))

## [1.4.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.3.0...bc-platform-1.4.0) (2026-11-04)


### New and changed

* **bench:** ab-benchmark cells record speculative draft totals ([#463](https://github.com/audiagentic/bigcherry/issues/463)) ([c8758b5](https://github.com/audiagentic/bigcherry/commit/c8758b5c7bf2903fafbde03c3795b321e24bf8cb))
* **bench:** engine counters per round and the small-lane row limit A/B (RAD10-02) ([#303](https://github.com/audiagentic/bigcherry/issues/303)) ([436f0e5](https://github.com/audiagentic/bigcherry/commit/436f0e5ccbd1dc4f8a9cd4191cd5af2b7faee52f))
* **bench:** stream-bench, concurrent streaming completions (RAD10-01) ([#300](https://github.com/audiagentic/bigcherry/issues/300)) ([bdb285c](https://github.com/audiagentic/bigcherry/commit/bdb285c2e4a08b25b98f32757834880953c8bfda))
* **build:** BU01 Radiance CI cache, release bundle and kernel recompiles ([#584](https://github.com/audiagentic/bigcherry/issues/584)) ([e92fd1a](https://github.com/audiagentic/bigcherry/commit/e92fd1a20b20af491e2252455a516190d1db3891))
* **build:** engine-aware build context, GPU-target option and default binary (RAD01 PR 4) ([#220](https://github.com/audiagentic/bigcherry/issues/220)) ([6d92679](https://github.com/audiagentic/bigcherry/commit/6d92679d6538ca68437e891ef31fc7b58318b53b))
* **build:** lanes build the engine's runtime and components; build identity binds them (RAD01 PR 8b) ([#225](https://github.com/audiagentic/bigcherry/issues/225)) ([4e4341f](https://github.com/audiagentic/bigcherry/commit/4e4341f50846cde2231710afbde7897575354a44))
* **campaign:** engine acceptance against stored baselines; stored KLD references (MEN17) ([#269](https://github.com/audiagentic/bigcherry/issues/269)) ([dd0e43a](https://github.com/audiagentic/bigcherry/commit/dd0e43af6754f748979cae09251226f4af22576c))
* **campaign:** engine adapters and sidecar processes for server A/B; radiance helper layout (MEN11) ([#247](https://github.com/audiagentic/bigcherry/issues/247)) ([18351e1](https://github.com/audiagentic/bigcherry/commit/18351e138aa6892c6283fd2ce3303503b3fc55d5))
* **campaign:** KLD through the server harness, component-setting evidence, radiance lab scripts retired (MEN11) ([#255](https://github.com/audiagentic/bigcherry/issues/255)) ([3466c93](https://github.com/audiagentic/bigcherry/commit/3466c9301c2fbf6f0944a64be3b8b1a4a77edf06))
* **campaign:** RAM-only CPU smoke test per engine, first phase of pin-bump (MEN15) ([#258](https://github.com/audiagentic/bigcherry/issues/258)) ([cdf9ce8](https://github.com/audiagentic/bigcherry/commit/cdf9ce82d425a7f5fcbd67032e1a32018c5e3868))
* **campaign:** server A/B names its engine; first Radiance A/B through ab-benchmark (RAD01 PR 8c) ([#226](https://github.com/audiagentic/bigcherry/issues/226)) ([20d4841](https://github.com/audiagentic/bigcherry/commit/20d48411e178406754ccd62cd6aab020d617ba33))
* **check:** TR14.STRING_LITERAL_NEWLINE, a string literal containing a real line break ([#304](https://github.com/audiagentic/bigcherry/issues/304)) ([01edebe](https://github.com/audiagentic/bigcherry/commit/01edebecb9926a3b6f732c2c33217099a81e149e))
* **ci:** reuse prebuilt Radiance engine and component layers ([#593](https://github.com/audiagentic/bigcherry/issues/593)) ([19b3a96](https://github.com/audiagentic/bigcherry/commit/19b3a962c203c488a5b9cf7a82c8ed306390cf19))
* **config:** each engine declares its recipes; Radiance recipes (RAD01 PR 3) ([#219](https://github.com/audiagentic/bigcherry/issues/219)) ([2d54ae9](https://github.com/audiagentic/bigcherry/commit/2d54ae9d843288522ebc029eaecd5af390eb8405))
* **config:** runtime profiles carry a component-checked environment (RAD01 PR 6) ([#222](https://github.com/audiagentic/bigcherry/issues/222)) ([645158b](https://github.com/audiagentic/bigcherry/commit/645158b4c4155dc6c920bb82c075c690da138b96))
* **experiment:** engine-neutral activation and KL quality evidence; radiance adapter (RAD01 PR 7) ([#223](https://github.com/audiagentic/bigcherry/issues/223)) ([c817656](https://github.com/audiagentic/bigcherry/commit/c8176562a3ce734f084f6ac60fc6b89b17d37dfb))
* **experiment:** KLD reports median, P99, P99.9 and top-1 agreement (RAD08) ([#249](https://github.com/audiagentic/bigcherry/issues/249)) ([9d98fcb](https://github.com/audiagentic/bigcherry/commit/9d98fcb4373b7ee451a5b0fcfad69f6dd2f6d873))
* **lab:** kbench_ab - per-op kernel A/B runs with progress, resume, probe and strict comparison ([#587](https://github.com/audiagentic/bigcherry/issues/587)) ([2a5d5cf](https://github.com/audiagentic/bigcherry/commit/2a5d5cf88552cc446606c5fe44bac64967dd1804))
* **lab:** radiance lab scripts take ROCM_PATH and device ordinals from the environment settings (BRVP05) ([#450](https://github.com/audiagentic/bigcherry/issues/450)) ([6ee6022](https://github.com/audiagentic/bigcherry/commit/6ee60222f79648f2356ef91832af7d2b4a10c504))
* **libr3:** checked runtime shared-memory layout_for(shape) beside the constexpr layout (RCS09-02) ([#321](https://github.com/audiagentic/bigcherry/issues/321)) ([9f954a1](https://github.com/audiagentic/bigcherry/commit/9f954a1e253ab15fbd9c2d0523fc2508b3dd2114))
* **libr3:** expert width and every remaining expert-count site are runtime (RCS09-05b, 07) ([#328](https://github.com/audiagentic/bigcherry/issues/328)) ([98c0545](https://github.com/audiagentic/bigcherry/commit/98c054592e5bc33f07027dce3b644c3231604a14))
* **libr3:** expert-backend contract with FP8 and W4 sizing and a capability probe (RCS05, RAD11) ([#317](https://github.com/audiagentic/bigcherry/issues/317)) ([54b9f6e](https://github.com/audiagentic/bigcherry/commit/54b9f6eba5bc81d13ed1a5be5a26636c3844f1c7))
* **libr3:** FP8 decode GEMV for the small lane (RAD14) ([#331](https://github.com/audiagentic/bigcherry/issues/331)) ([8d01d69](https://github.com/audiagentic/bigcherry/commit/8d01d6952c38840e0a8aca08a537fcd5b88fb522))
* **libr3:** helper small-lane classes, protocol v13, lane A/B harness (RAD12) ([#314](https://github.com/audiagentic/bigcherry/issues/314)) ([a4b66af](https://github.com/audiagentic/bigcherry/commit/a4b66af38b614cf805f895e10130d0f7f2afe5bd))
* **libr3:** the worker serves FP8 block-scaled experts through radiance's fp8a8 grouped GEMM (RAD13) ([#330](https://github.com/audiagentic/bigcherry/issues/330)) ([44f7637](https://github.com/audiagentic/bigcherry/commit/44f7637b7d1a1a6f201afbacaa4f14c6138fe5c4))
* **patch:** add opt-in prompt KV padding (1362) ([6b9dd85](https://github.com/audiagentic/bigcherry/commit/6b9dd85324df8233f98162af04baf125f404da14))
* **patch:** engine-declared patch ID prefix; radiance patches become rad0001-rad0003 ([#232](https://github.com/audiagentic/bigcherry/issues/232)) ([34cf484](https://github.com/audiagentic/bigcherry/commit/34cf4840aaac52a17f8f0f37cc79bdc1849f3a3f))
* **patch:** engine-explicit patch registry and pinned source (RAD01 PR 2) ([#216](https://github.com/audiagentic/bigcherry/issues/216)) ([1328f1e](https://github.com/audiagentic/bigcherry/commit/1328f1ec993598765c609dea90b06e9fd8f6d1e3))
* **patch:** engine-explicit patch registry and pinned source, every caller migrated (RAD01 PR 2) ([#213](https://github.com/audiagentic/bigcherry/issues/213)) ([7d0de68](https://github.com/audiagentic/bigcherry/commit/7d0de68c5fabacb3b972ac098c8ce16db751acb7))
* **patch:** keep the shelved 1361 and 1356 code on main (evaluated, default off) ([d894ac1](https://github.com/audiagentic/bigcherry/commit/d894ac1c37a6a961f09f0eb667f1b65dadf2e551))
* **patch:** keep the shelved code on main - 1361 as an evaluated patch, 1356 with its lock attempt, harness draft-model mode ([1b6aca6](https://github.com/audiagentic/bigcherry/commit/1b6aca6da7ecb3fbc9ddd7622ffe4595a00b29fe))
* **patch:** opt-in KV padding so prompt batches reuse the graph (1362) ([1c5c4f2](https://github.com/audiagentic/bigcherry/commit/1c5c4f20476296f6b7aafdbfb09d049c5ccd44bf))
* **patch:** promote rad0002_moe_remote_handoff ([#546](https://github.com/audiagentic/bigcherry/issues/546)) ([f1d49c7](https://github.com/audiagentic/bigcherry/commit/f1d49c78c747f335371e5976049e06c034bbab2b))
* **patch:** promote rad0008_hc_upmix_rt_sweep to validated in serving-core (RAD18) ([#389](https://github.com/audiagentic/bigcherry/issues/389)) ([1787a7a](https://github.com/audiagentic/bigcherry/commit/1787a7ad066769323c3ac9c064fef33c7cd21f71))
* **radiance:** 16-byte accesses for the helper's activation copy and result write (R3_MOE_HELPER_VECIO, default on) (RAD06) ([#278](https://github.com/audiagentic/bigcherry/issues/278)) ([e5f778c](https://github.com/audiagentic/bigcherry/commit/e5f778c263d6c8d2746c5b7ca1c98a21dbaafdcf))
* **radiance:** arm helper small-lane waits only inside an inference burst (RAD20 Option A) ([#422](https://github.com/audiagentic/bigcherry/issues/422)) ([cb80f77](https://github.com/audiagentic/bigcherry/commit/cb80f770a8bec0050dffd20422ffc27095d2c02a))
* **radiance:** bc-gfx12 moe GEMV default on - owner-accepted single-model evidence (RAD15) ([#361](https://github.com/audiagentic/bigcherry/issues/361)) ([897fc8d](https://github.com/audiagentic/bigcherry/commit/897fc8d8131ebf271efbe719bf4915b64ba84dd4))
* **radiance:** bc-gfx12 plugin - moe_gemm_q fp8a8 decode GEMV ahead of libr4d (RAD15) ([#355](https://github.com/audiagentic/bigcherry/issues/355)) ([87a7d6e](https://github.com/audiagentic/bigcherry/commit/87a7d6ec04b29d264663105ea109d803a3cc7133))
* **radiance:** bump to radiance 1.8.0 (MEN12) ([#289](https://github.com/audiagentic/bigcherry/issues/289)) ([d912921](https://github.com/audiagentic/bigcherry/commit/d912921b37eab73d8ad28d2cf2fe74c2e8e7dd18))
* **radiance:** card types and layouts are configuration, not code (RAD23) ([#472](https://github.com/audiagentic/bigcherry/issues/472)) ([2439b90](https://github.com/audiagentic/bigcherry/commit/2439b90de238836eb7813e5b348692de4fa22c4b))
* **radiance:** complete rad0007's FP8 down-product epilogue, validated at real scale (RAD17) ([#371](https://github.com/audiagentic/bigcherry/issues/371)) ([06225d4](https://github.com/audiagentic/bigcherry/commit/06225d455a94e2deece64e52d92750e92a2befe1))
* **radiance:** confirm hc_read's real W_down row stride against the live container (RAD17) ([#366](https://github.com/audiagentic/bigcherry/issues/366)) ([200f4f6](https://github.com/audiagentic/bigcherry/commit/200f4f6cc87cbf7ab185350641a57cca6c41a9ef))
* **radiance:** decode-path logprob quality check (RAD15) ([#356](https://github.com/audiagentic/bigcherry/issues/356)) ([c7075dd](https://github.com/audiagentic/bigcherry/commit/c7075dd3de8d16b1f4fa5d9a7a51d34f444884bd))
* **radiance:** engine fails fast when a helper dies (RAD20 helper liveness) ([#427](https://github.com/audiagentic/bigcherry/issues/427)) ([83834d9](https://github.com/audiagentic/bigcherry/commit/83834d9a53925d3e695abac8f10facc6642c6fdd))
* **radiance:** engine patches 0001-0003 as patch packages (RAD01 PR 1) ([#210](https://github.com/audiagentic/bigcherry/issues/210)) ([d0ae82e](https://github.com/audiagentic/bigcherry/commit/d0ae82ea26cb56214f18b5d0c44bf5912c6414a1))
* **radiance:** f16 WMMA MoE GEMM in the helpers (R3_MOE_FP16, default on) + replay sweep harness (RAD06) ([#276](https://github.com/audiagentic/bigcherry/issues/276)) ([104a296](https://github.com/audiagentic/bigcherry/commit/104a2961042b51583845cc357486f7fe87dd22a9))
* **radiance:** few-rows kernel on the decode lane (R3_MOE_HELPER_ROWS_SMALL, default off, evaluated) (RAD06) ([#283](https://github.com/audiagentic/bigcherry/issues/283)) ([a43814a](https://github.com/audiagentic/bigcherry/commit/a43814a47fed82e54c5eedabd501463d11d75505))
* **radiance:** Flash-Next A/B, trace and lane configs (RAD06) ([#347](https://github.com/audiagentic/bigcherry/issues/347)) ([4d29289](https://github.com/audiagentic/bigcherry/commit/4d2928984360d494cd598a1ecc2b24b379e3afe1))
* **radiance:** fold the small lane's activation copy and table selection into the fused routing kernel (RAD06) ([#284](https://github.com/audiagentic/bigcherry/issues/284)) ([8ee6fe9](https://github.com/audiagentic/bigcherry/commit/8ee6fe9a24f3f3e41be78cce8291d2eacd1e96ba))
* **radiance:** fp16 helper-row combine with an F16C CPU path, off by default (RAD18, RAD23) ([#404](https://github.com/audiagentic/bigcherry/issues/404)) ([a9f0faa](https://github.com/audiagentic/bigcherry/commit/a9f0faac4f11d618490f285ae574f70982bd3609))
* **radiance:** FP8 down-product cross-thread quantiser proven end-to-end on real data (RAD15) ([#360](https://github.com/audiagentic/bigcherry/issues/360)) ([9c85765](https://github.com/audiagentic/bigcherry/commit/9c85765eb811f07d6251e00d1111ae99db0ae647))
* **radiance:** FP8 WMMA hc_read down-product validated correct on gfx1201 (RAD15) ([#359](https://github.com/audiagentic/bigcherry/issues/359)) ([bdac8a3](https://github.com/audiagentic/bigcherry/commit/bdac8a3a9176371d888b9d65afd3d87cbba63253))
* **radiance:** fused small-lane routing (decode +5-8%), unprofiled critical-path trace, protocol version 12 (RAD06/RHP) ([#282](https://github.com/audiagentic/bigcherry/issues/282)) ([18b9c68](https://github.com/audiagentic/bigcherry/commit/18b9c680989d03f1626d77fb31427674208b51dd))
* **radiance:** gfx1030 backend for the remote-MoE helper (RCS07) ([#464](https://github.com/audiagentic/bigcherry/issues/464)) ([e19caab](https://github.com/audiagentic/bigcherry/commit/e19caab087a0c3b9203edaf49469017d62c97e5e))
* **radiance:** hc_up_mix_wide_kernel PF2 RT sweep, default off (RAD17/RAD18) ([#381](https://github.com/audiagentic/bigcherry/issues/381)) ([7f81bb1](https://github.com/audiagentic/bigcherry/commit/7f81bb1a1d220f697b18572640a30938b5178b6f))
* **radiance:** heat-placement plans reviewed against 1.14.0; seed planner worker_heat.h (RHP) ([#471](https://github.com/audiagentic/bigcherry/issues/471)) ([c8b30ca](https://github.com/audiagentic/bigcherry/commit/c8b30cad4fef0ec5b7857633da2f418571991320))
* **radiance:** helper request capture/replay + GEMV_LARGE_ROWS (default off) (RAD06) ([#274](https://github.com/audiagentic/bigcherry/issues/274)) ([24b4563](https://github.com/audiagentic/bigcherry/commit/24b45633adcc86848325f3fcffeb42ea385a791f))
* **radiance:** helper small lanes run on efficiency cores when the CPU has them (PWR03) ([#448](https://github.com/audiagentic/bigcherry/issues/448)) ([89d98c7](https://github.com/audiagentic/bigcherry/commit/89d98c7d7060b5b6a295ed4ca0fc4559816b4b65))
* **radiance:** helper trace wall clock, per-round trace report and the RAD10-02 findings ([#307](https://github.com/audiagentic/bigcherry/issues/307)) ([fa64110](https://github.com/audiagentic/bigcherry/commit/fa6411044015cf4ddd5c2fd922ad473e7a41afee))
* **radiance:** helper-row combine (off by default), blocking waits, and the internal-refs redaction ([#394](https://github.com/audiagentic/bigcherry/issues/394)) ([892f74d](https://github.com/audiagentic/bigcherry/commit/892f74d9e736e7889e039141e46b31ceec3a5d25))
* **radiance:** helper-row combine for two to four helpers (protocol v20, RAD23) ([#485](https://github.com/audiagentic/bigcherry/issues/485)) ([40b4802](https://github.com/audiagentic/bigcherry/commit/40b48023f7b5e91d9d593a34219a703e25b9cc03))
* **radiance:** inference-burst lifecycle callback from the engine loop (RAD20 phase 1) ([#420](https://github.com/audiagentic/bigcherry/issues/420)) ([4df1d51](https://github.com/audiagentic/bigcherry/commit/4df1d51d10c1208f18715810a5663ee9c7c960dc))
* **radiance:** kbench_step joins each graph instance to its timed geometry, leaves out vision, counts MTP per draft pass (RAD15 step 1) ([#351](https://github.com/audiagentic/bigcherry/issues/351)) ([8005353](https://github.com/audiagentic/bigcherry/commit/800535375fb5d73c2b2dc43fd8a2bd6ff58b4007))
* **radiance:** libr2 f16 tile without LDS exchange; RAD23 findings on the 6900 XT (RAD23) ([#473](https://github.com/audiagentic/bigcherry/issues/473)) ([b22e0ae](https://github.com/audiagentic/bigcherry/commit/b22e0aeab74c6851a99317fc94644e6ca48da94f))
* **radiance:** libr2, the RDNA2 kernel plugin, as its own component (RCS07, RAD23) ([#469](https://github.com/audiagentic/bigcherry/issues/469)) ([f7e131b](https://github.com/audiagentic/bigcherry/commit/f7e131b1ec837a7f856e4c06d7b9b9c14530bfbb))
* **radiance:** libr3 as a declared engine component with typed runtime settings (RAD01 PR 5) ([#221](https://github.com/audiagentic/bigcherry/issues/221)) ([69220d4](https://github.com/audiagentic/bigcherry/commit/69220d41415c3454ebb3a8bf247881c2e70ab290))
* **radiance:** live route-histogram snapshots while the engine runs (RHP02, RHP08) ([#474](https://github.com/audiagentic/bigcherry/issues/474)) ([76a4288](https://github.com/audiagentic/bigcherry/commit/76a42887c6269a5c4ba709189ba9c67383734289))
* **radiance:** long-run tile split (R3_MOE_HELPER_MOE_LONG_ROWS, default off, evaluated) + counter/lab scripts (RAD06) ([#275](https://github.com/audiagentic/bigcherry/issues/275)) ([7588efe](https://github.com/audiagentic/bigcherry/commit/7588efeebd5a4c06cb74d5198a9ad20d35ddc96b))
* **radiance:** moe-remote mailbox protocol v23 layout - canonical owner generations and placement epochs (RHP11 slice A) ([#513](https://github.com/audiagentic/bigcherry/issues/513)) ([99eb787](https://github.com/audiagentic/bigcherry/commit/99eb7870250cbc5f1635c4b8b49269843463a75b))
* **radiance:** MTP prefix-cache bisection tooling, rad0006 and 35B model page (RAD14) ([#332](https://github.com/audiagentic/bigcherry/issues/332)) ([aafa7e9](https://github.com/audiagentic/bigcherry/commit/aafa7e91f6e8b55c7f06d235e2d180c33cee0ba9))
* **radiance:** packed-f16 two-row FP8 decode GEMV is the FP8 default (RAD14) ([#338](https://github.com/audiagentic/bigcherry/issues/338)) ([daef528](https://github.com/audiagentic/bigcherry/commit/daef52809e789cc6023374adf2775810afe2682b))
* **radiance:** packed-f16 W4 decode GEMV is the helper default (validated, RAD23) ([#509](https://github.com/audiagentic/bigcherry/issues/509)) ([9ec7721](https://github.com/audiagentic/bigcherry/commit/9ec7721a256256c19adceec98d5bbafd3511a4e2))
* **radiance:** per-iteration dump for the RAD20 barrier-wake harness ([#425](https://github.com/audiagentic/bigcherry/issues/425)) ([792eb59](https://github.com/audiagentic/bigcherry/commit/792eb59490bcaf888178d850b9925515d8e2f079))
* **radiance:** per-layer cost-balanced helper ownership (R3_MOE_HELPER_BALANCE, default off, evaluated) (RAD06/RHP) ([#280](https://github.com/audiagentic/bigcherry/issues/280)) ([afc8ca5](https://github.com/audiagentic/bigcherry/commit/afc8ca59218f15b31105a1860940f160b03981ea))
* **radiance:** per-pass placement ticket via an ordered pre-pass kernel (RHP11 slice C step 1) ([#522](https://github.com/audiagentic/bigcherry/issues/522)) ([70b2114](https://github.com/audiagentic/bigcherry/commit/70b2114eb38a844abe12a482bd96b393c159f47c))
* **radiance:** per-request helper stage stamps and the combine's per-step timing in TRACE (protocol v21, RAD40) ([#496](https://github.com/audiagentic/bigcherry/issues/496)) ([3948d14](https://github.com/audiagentic/bigcherry/commit/3948d14ebfad5906e6c61fead14f2353939b83c3))
* **radiance:** placement-epoch controller, helper slot ledger and peak-load heat policy (RHP11 slice B) ([#515](https://github.com/audiagentic/bigcherry/issues/515)) ([bbe298d](https://github.com/audiagentic/bigcherry/commit/bbe298d6d024a2526c5665ba0801e59dd15e5b1d))
* **radiance:** port to radiance 1.7.0 - thin-hook rad0002, diagnostics in rad0004, plugins on ABI 17, natives ported (MEN12) ([#261](https://github.com/audiagentic/bigcherry/issues/261)) ([16975a1](https://github.com/audiagentic/bigcherry/commit/16975a1cca169cb01e18a8bf9aadf26ba65414f7))
* **radiance:** PWR01 whole-system power baseline harness ([#435](https://github.com/audiagentic/bigcherry/issues/435)) ([9b955fe](https://github.com/audiagentic/bigcherry/commit/9b955fea8f1373e183b799293e2bc75b16e517cf))
* **radiance:** PWR02 sweep and soak tooling (clock, voltage offset, power cap; decode text identity) ([#446](https://github.com/audiagentic/bigcherry/issues/446)) ([34d9de3](https://github.com/audiagentic/bigcherry/commit/34d9de39ec1425c53c588206f629202b2cb1bcfb))
* **radiance:** qwen27b-2xtx layout - Qwen3.8-27B MXFP4 tensor-parallel over two RDNA3 cards ([#573](https://github.com/audiagentic/bigcherry/issues/573)) ([509d991](https://github.com/audiagentic/bigcherry/commit/509d991b83c0f42ad0d6295beb22a9feefe5da99))
* **radiance:** Qwen3.6-35B-A3B engine-alone stream baseline (RCS09 genericity check) ([#316](https://github.com/audiagentic/bigcherry/issues/316)) ([8d899b0](https://github.com/audiagentic/bigcherry/commit/8d899b063fbebe48b9958265b46f7b129f2d3ef0))
* **radiance:** R3_MOE_AHALF (default on), real-activation helper capture, replay sweep checksum (RAD06) ([#277](https://github.com/audiagentic/bigcherry/issues/277)) ([43ef74f](https://github.com/audiagentic/bigcherry/commit/43ef74fc81aedcdb06b5e6df7a2c7d302c049ee4))
* **radiance:** R9700 engine with two XTX expert helpers - GPU mailbox protocol, placement, decode GEMV (RAD02-RAD06, RAD09) ([#236](https://github.com/audiagentic/bigcherry/issues/236)) ([88e9abc](https://github.com/audiagentic/bigcherry/commit/88e9abcb795f87fa31f753a3dbbcfb42f2ed051c))
* **radiance:** rad0007 FP8 WMMA down-product scaffold, inert (RAD15/RAD17) ([#370](https://github.com/audiagentic/bigcherry/issues/370)) ([dec8f43](https://github.com/audiagentic/bigcherry/commit/dec8f43fe4cbd663ed8a444c3b0b6e46e14b5510))
* **radiance:** rad0009 serving manifest - engine starts from a strict bc-serve manifest (RSC07) ([#523](https://github.com/audiagentic/bigcherry/issues/523)) ([54c8b3c](https://github.com/audiagentic/bigcherry/commit/54c8b3c6bd5864e018bbf2d5aaff60f5e09111d5))
* **radiance:** RAD20 lab harnesses from the blocking-lanes branch ([#433](https://github.com/audiagentic/bigcherry/issues/433)) ([e114f91](https://github.com/audiagentic/bigcherry/commit/e114f9130d8dd3cf332b53122b90639656db5d6b))
* **radiance:** RAD20 option B barrier wake-latency lab harness ([#423](https://github.com/audiagentic/bigcherry/issues/423)) ([34f39ec](https://github.com/audiagentic/bigcherry/commit/34f39ecce188f6fc8211b467cca135e9a021df71))
* **radiance:** RAD25 harness - blocking completion events vs yield (not adopted) ([#432](https://github.com/audiagentic/bigcherry/issues/432)) ([eea6dfb](https://github.com/audiagentic/bigcherry/commit/eea6dfb0200fa16cd185e29779eb4d0c7fbf277c))
* **radiance:** remote-MoE segment laid out for its slot count, up to four helpers (RAD23 stage 2) ([#467](https://github.com/audiagentic/bigcherry/issues/467)) ([b73ed9a](https://github.com/audiagentic/bigcherry/commit/b73ed9abc12a95c589ada3a2039daeee327ebba9))
* **radiance:** replay_hash cross-build bit-identity check for the worker (RCS05) ([#335](https://github.com/audiagentic/bigcherry/issues/335)) ([88a7ccf](https://github.com/audiagentic/bigcherry/commit/88a7ccfa4ae417fa4a2e7f6251146615cebe8a35))
* **radiance:** RHP slice H part 1 - heat source interface and policy-input builder (card-free, not wired) ([#591](https://github.com/audiagentic/bigcherry/issues/591)) ([40829e0](https://github.com/audiagentic/bigcherry/commit/40829e0dfff5ee5bbf8e03c52e528956f5fb9aee))
* **radiance:** RHP01 part 1 - rad0010 routing-evidence diagnostic patch ([#582](https://github.com/audiagentic/bigcherry/issues/582)) ([f48cc55](https://github.com/audiagentic/bigcherry/commit/f48cc5560e612faa81163627019223a557e19169))
* **radiance:** RHP07-01 host-only placement simulator and trace format ([#293](https://github.com/audiagentic/bigcherry/issues/293)) ([af8de5d](https://github.com/audiagentic/bigcherry/commit/af8de5df9d0f8991a32ff93c7b37fa04a3cf2a97))
* **radiance:** RHP11 slice C - per-step admission, consumption proof and safe placement drain ([#542](https://github.com/audiagentic/bigcherry/issues/542)) ([2f5fc39](https://github.com/audiagentic/bigcherry/commit/2f5fc39df5e11e30bef7d7109998d4d2506c8663))
* **radiance:** RHP11 slice D - live owner-map generations on the engine GPU, full epoch cycle ([#557](https://github.com/audiagentic/bigcherry/issues/557)) ([78704e2](https://github.com/audiagentic/bigcherry/commit/78704e2fa32676b2ac38821cc7e031b804ea396c))
* **radiance:** RHP11 slice E - live helper slot migration ([#558](https://github.com/audiagentic/bigcherry/issues/558)) ([c78a819](https://github.com/audiagentic/bigcherry/commit/c78a8191d57004b6cd67d5645a74f0f2f5b158c4))
* **radiance:** RHP11 slices F and G - combine epoch checks, v23 segment requirement, forced-move harness ([#572](https://github.com/audiagentic/bigcherry/issues/572)) ([aa38683](https://github.com/audiagentic/bigcherry/commit/aa38683d3dc457310dd88e4d15d91bfa8eddc94f))
* **radiance:** serving component - strict C++ schema, loader, detection and bc-serve explain (RSC01 slice 1) ([#521](https://github.com/audiagentic/bigcherry/issues/521)) ([68d6a62](https://github.com/audiagentic/bigcherry/commit/68d6a62b6c712b0f0c882efd16c22d05f971b3a9))
* **radiance:** shape harness - kbench_step.py and selection-table config ([#346](https://github.com/audiagentic/bigcherry/issues/346)) ([db0724a](https://github.com/audiagentic/bigcherry/commit/db0724ae93b0525a9cafe608e292d8b5b0bbc455))
* **radiance:** sparse large-lane activation copy; 6900 XT floor, tail and bump findings (RAD23) ([#478](https://github.com/audiagentic/bigcherry/issues/478)) ([c6fcb49](https://github.com/audiagentic/bigcherry/commit/c6fcb497e311d2c283b5c1ab8a6e2b64c65c7434))
* **radiance:** standalone reproducer for the gfx1100 MES idle-power defect ([#421](https://github.com/audiagentic/bigcherry/issues/421)) ([6fa6186](https://github.com/audiagentic/bigcherry/commit/6fa6186aceeed85b5451211c200feadd7a753ae1))
* **radiance:** the engine checks its live memory plan at every start through the shared v1 library (RSC03 on v1) ([#538](https://github.com/audiagentic/bigcherry/issues/538)) ([7f26008](https://github.com/audiagentic/bigcherry/commit/7f26008b9a2f6432f9d80304c3b5f6319d39a315))
* **radiance:** the engine's decode-sized activation staging joins the publish kernel (R3_MOE_HELPER_FUSESTAGE, default on) (RAD06) ([#285](https://github.com/audiagentic/bigcherry/issues/285)) ([8e6605d](https://github.com/audiagentic/bigcherry/commit/8e6605daccc4b4acbc54f4475a87a6c4d16cc718))
* **radiance:** validate FP8 down-product against hc_read's real packed weight layout (RAD17) ([#368](https://github.com/audiagentic/bigcherry/issues/368)) ([ca85896](https://github.com/audiagentic/bigcherry/commit/ca85896bcb07d46068a9bb5f39d22b7f71daf3b8))
* **radiance:** validate GPT's wave-per-128-group FP8 quantisation pre-pass (RAD17) ([#367](https://github.com/audiagentic/bigcherry/issues/367)) ([aa49543](https://github.com/audiagentic/bigcherry/commit/aa4954342f3f9def319ecb5af284c21f03c761ac))
* **radiance:** validate the five libr3 helper settings with run evidence (RAD06) ([#288](https://github.com/audiagentic/bigcherry/issues/288)) ([6e27103](https://github.com/audiagentic/bigcherry/commit/6e27103f88b7c5a4787805c474d04b357793f37b))
* **radiance:** W4 packed-f16 decode GEMV, parked as evaluated (RAD14) ([#345](https://github.com/audiagentic/bigcherry/issues/345)) ([805062f](https://github.com/audiagentic/bigcherry/commit/805062f20778089a34a7d32a5a449f78da61de52))
* **radiance:** wide FP8 decode GEMV (default for FP8), few-rows FP8 kernel, multi-row GEMV (evaluated), kernel-time replay tooling (RAD14) ([#337](https://github.com/audiagentic/bigcherry/issues/337)) ([452fd35](https://github.com/audiagentic/bigcherry/commit/452fd35766cfa0278e8fc415f3f776c42e3bf5d2))
* **release:** add pin-bump source compile phase ([b44b6f8](https://github.com/audiagentic/bigcherry/commit/b44b6f8a6bc272eb862fb67dafbfb88da48c2814))
* **release:** engine-agnostic patch-promote (MEN25) ([#390](https://github.com/audiagentic/bigcherry/issues/390)) ([2540b55](https://github.com/audiagentic/bigcherry/commit/2540b55d0e7eab4207fc2674eb2e54b719252bf9))
* **release:** native rewrite drift phase; pin-release confirm-then-run and release PR checks (MEN19) ([#271](https://github.com/audiagentic/bigcherry/issues/271)) ([12dc261](https://github.com/audiagentic/bigcherry/commit/12dc261ad6f73cba90790ec5cd34c96aad7e1e16))
* **release:** per-engine bump and audit gates; radiance component gate (MEN10 step f) ([#260](https://github.com/audiagentic/bigcherry/issues/260)) ([1ff34bb](https://github.com/audiagentic/bigcherry/commit/1ff34bbcc963151dba8e341468a5f22eb0f9a92e))
* **release:** pin-bump builds the bumped engine through its lane and smokes that build (MEN16) ([#268](https://github.com/audiagentic/bigcherry/issues/268)) ([e72e42f](https://github.com/audiagentic/bigcherry/commit/e72e42fbb8bebbc139194a1cf6a4994cf9ea7e50))
* **release:** pin-bump runs only the bumped engine's patch tests (MEN24) ([#349](https://github.com/audiagentic/bigcherry/issues/349)) ([e3de454](https://github.com/audiagentic/bigcherry/commit/e3de45416780ae76d03604c0c0b1bef498eeb06c))
* **release:** pin-bump runs the source compile check as its own phase ([5f9d880](https://github.com/audiagentic/bigcherry/commit/5f9d8804765d0a226783267128931ebd35a95993))
* **release:** radiance release line with upstream-as-major versions (MEN13) ([#252](https://github.com/audiagentic/bigcherry/issues/252)) ([51798f7](https://github.com/audiagentic/bigcherry/commit/51798f7afbcd8c33c5081ca076c748017a27438f))
* **serving:** bc-serve --write-manifest writes a v1 serving manifest from the resolver (RSC08 S2a) ([#578](https://github.com/audiagentic/bigcherry/issues/578)) ([a8e9554](https://github.com/audiagentic/bigcherry/commit/a8e9554d8f46948ba3a1574925cb060e66e25fcc))
* **serving:** RFC 8785 JCS for the v1 manifest subset; plan item RSC08 ([#530](https://github.com/audiagentic/bigcherry/issues/530)) ([d588513](https://github.com/audiagentic/bigcherry/commit/d58851307ef8378b716414dffcd60de604af1023))
* **serving:** schema defaults with verified sources and the section 7 provenance coverage rule (RSC08 S1c) ([#548](https://github.com/audiagentic/bigcherry/issues/548)) ([6aeeeed](https://github.com/audiagentic/bigcherry/commit/6aeeeed8b13342b00d3ed7c1eb4f0d57a2b0fa76))
* **serving:** the shared strict v1 reader: structured errors, generated codec, semantics, admission check ([#536](https://github.com/audiagentic/bigcherry/issues/536)) ([925950d](https://github.com/audiagentic/bigcherry/commit/925950d7083320cb75fa40212323a6492709dd57))
* **serving:** v1 contract field registry and generator (schema, typed model, field reference, fingerprint) ([#535](https://github.com/audiagentic/bigcherry/issues/535)) ([6a3d114](https://github.com/audiagentic/bigcherry/commit/6a3d11433005169b4064f62dc239e4228f5b2eb0))
* **serving:** verify_owner_map checks owned sets and exact device bytes against the planner (RSC08 S1a) ([#547](https://github.com/audiagentic/bigcherry/issues/547)) ([1a3785d](https://github.com/audiagentic/bigcherry/commit/1a3785dfd954e7f7eccaa419a1324620c21a2d79))
* **tooling:** bigcherry gpu-power status|apply|restore (PWR04 slice 2) ([#440](https://github.com/audiagentic/bigcherry/issues/440)) ([43887ec](https://github.com/audiagentic/bigcherry/commit/43887ecbf4933c5c68792c40b76705d3381f58a9))
* **tooling:** bigcherry host-check - warn when RAPL is unreadable or a card's configured power settings are not applied (PWR04) ([#441](https://github.com/audiagentic/bigcherry/issues/441)) ([08db0b4](https://github.com/audiagentic/bigcherry/commit/08db0b40735fdff86e29012c0b34c4a23354f6fb))
* **tooling:** bigcherry remote run/status/wait for GPU-host lab runs (MEN18) ([#267](https://github.com/audiagentic/bigcherry/issues/267)) ([3d9ade7](https://github.com/audiagentic/bigcherry/commit/3d9ade724342397f0af4155ef7c60d8d784ec98b))
* **tooling:** boot unit for per-card GPU power settings (PWR04) ([#447](https://github.com/audiagentic/bigcherry/issues/447)) ([5986d81](https://github.com/audiagentic/bigcherry/commit/5986d8172758c5d149a03007e6f7f457b2d4e3dc))
* **tooling:** bump keeps release pins in step automatically (BPB02) ([#452](https://github.com/audiagentic/bigcherry/issues/452)) ([e68a1c8](https://github.com/audiagentic/bigcherry/commit/e68a1c85f4d81ab8150fa80ab569e33d8c3339e3))
* **tooling:** GPU power settings pick a backend by the card's kernel driver; cards without one are refused ([#442](https://github.com/audiagentic/bigcherry/issues/442)) ([8ea722a](https://github.com/audiagentic/bigcherry/commit/8ea722a7b37c03accfb3c048e8d2cc890f14d6b0))
* **tooling:** gpu-power applied by the launch, granted once with sudo (PWR04) ([#453](https://github.com/audiagentic/bigcherry/issues/453)) ([bc6ecb8](https://github.com/audiagentic/bigcherry/commit/bc6ecb87a998d52044d93a9f83c65a3920667dff))
* **tooling:** gpu-power blocked messages as numbered steps per case ([#455](https://github.com/audiagentic/bigcherry/issues/455)) ([a67ddbf](https://github.com/audiagentic/bigcherry/commit/a67ddbf5f77ab788290cd229934ca2a22c280977))
* **tooling:** gpu-power container setup without bigcherry on the host ([#457](https://github.com/audiagentic/bigcherry/issues/457)) ([c5c9fdc](https://github.com/audiagentic/bigcherry/commit/c5c9fdcdb129f51877c788d7c60851de853b3a00))
* **tooling:** gpu-power restores what ran before, sets up from scratch, self-contained (PWR04) ([#456](https://github.com/audiagentic/bigcherry/issues/456)) ([de4b7e7](https://github.com/audiagentic/bigcherry/commit/de4b7e75efd7029f0edb731e17c8eee79d0cb45f))
* **tooling:** gpu-power: own group bigcherry-gpu, and container read-only /sys advice (PWR04) ([#454](https://github.com/audiagentic/bigcherry/issues/454)) ([87117af](https://github.com/audiagentic/bigcherry/commit/87117af42e628ed2d510fe914b600a1c7b947bdf))
* **tooling:** lab worktree lint and slice status/prune --lab (WSL07) ([#429](https://github.com/audiagentic/bigcherry/issues/429)) ([8c4460c](https://github.com/audiagentic/bigcherry/commit/8c4460c9ebc643fbb09746354b3ea93dc236529e))
* **tooling:** per-device power settings in the environment config (PWR04 slice 1) ([#439](https://github.com/audiagentic/bigcherry/issues/439)) ([1d941a9](https://github.com/audiagentic/bigcherry/commit/1d941a9dd0d65e8745c87137f127a3c3748e6935))
* **tools:** Flash-Next ENGINE_WRAP, short probe and host-link test (RAD23) ([#487](https://github.com/audiagentic/bigcherry/issues/487)) ([d248d8e](https://github.com/audiagentic/bigcherry/commit/d248d8e42004761c97ee1d8a6b29696eb7f26293))
* **tools:** Flash-Next launcher can add the RX 6900 XT as a third helper (--tail-mib) (RAD23) ([#470](https://github.com/audiagentic/bigcherry/issues/470)) ([b762695](https://github.com/audiagentic/bigcherry/commit/b76269595304ba5ddfbdddc51eb8b0321cb63e6a))
* **tools:** Flash-Next launcher defaults to 8 sessions at the trained 256K context (RAD23) ([#483](https://github.com/audiagentic/bigcherry/issues/483)) ([73a02f9](https://github.com/audiagentic/bigcherry/commit/73a02f9eddccf96e8a0c5647fd4642abed8e7184))
* **tools:** Flash-Next launcher funds a 12 GiB host KV tier from a right-sized 9 GiB host pool ([#512](https://github.com/audiagentic/bigcherry/issues/512)) ([3933aad](https://github.com/audiagentic/bigcherry/commit/3933aad618871abbd96598df37c3a07e7ae3e304))
* **tools:** Flash-Next launcher runs multi-stream decode on the packed-f16 W4 GEMV ([#505](https://github.com/audiagentic/bigcherry/issues/505)) ([95ff28f](https://github.com/audiagentic/bigcherry/commit/95ff28fa8afd60fd601671e7921f09e7f95620f5))
* **tools:** flashnext-4gpu with the combine is the launcher default (RAD23) ([#488](https://github.com/audiagentic/bigcherry/issues/488)) ([5076e78](https://github.com/audiagentic/bigcherry/commit/5076e78d2393c16c5d1271aa5cbfd14ef7c9dd64))
* **tools:** heat-drift.py, the RHP05 stage A check of the active heat file (RAD23) ([#489](https://github.com/audiagentic/bigcherry/issues/489)) ([a42a296](https://github.com/audiagentic/bigcherry/commit/a42a29629411a214581ac52aa92a9cb06a312807))
* **tools:** heat-watch.py, RHP05 stage A recommend-only drift watch ([#501](https://github.com/audiagentic/bigcherry/issues/501)) ([c13c693](https://github.com/audiagentic/bigcherry/commit/c13c693c01b0ef416c4defeb36110b2059b53cb3))
* **tools:** launcher --record-heat and heat-invert.py (RHP08, RHP10) ([#477](https://github.com/audiagentic/bigcherry/issues/477)) ([1eb5a6e](https://github.com/audiagentic/bigcherry/commit/1eb5a6e64abb8e3d69a01a0431f6786ed5e23140))
* **tools:** the Flash-Next launcher records heat by default and prints the drift-watch command (RHP02, RHP05) ([#502](https://github.com/audiagentic/bigcherry/issues/502)) ([9894d93](https://github.com/audiagentic/bigcherry/commit/9894d93afb97819a72e7ce9cb6336410340f92bf))
* **workspace:** inspect build and source caches without GC (WSL04) ([#409](https://github.com/audiagentic/bigcherry/issues/409)) ([42c0442](https://github.com/audiagentic/bigcherry/commit/42c0442eb9519313ea4bb6b1892235cce791718e))
* **workspace:** inventory legacy work-root objects safely (WSL06) ([#410](https://github.com/audiagentic/bigcherry/issues/410)) ([3912060](https://github.com/audiagentic/bigcherry/commit/3912060c75650a84f9aebb2ce4fd3319176e627c))
* **workspace:** journalled quarantine, restore and purge of a harvested run's bulk (WSL03) ([#315](https://github.com/audiagentic/bigcherry/issues/315)) ([e3c06c4](https://github.com/audiagentic/bigcherry/commit/e3c06c45782f347d62e331ae5c7f4026572c87ba))
* **workspace:** managed work root - run manifest, run creation, read-only inventory, bigcherry run and clean (WSL01, WSL03 skeleton) ([#311](https://github.com/audiagentic/bigcherry/issues/311)) ([96ad316](https://github.com/audiagentic/bigcherry/commit/96ad3167d28aefbed300e1a3c1521c03716579d5))
* **workspace:** run harvest writes a hash-verified evidence bundle (WSL02) ([#312](https://github.com/audiagentic/bigcherry/issues/312)) ([6bc7865](https://github.com/audiagentic/bigcherry/commit/6bc7865680a81423ccd50a3228989b9bde5f89dd))


### Fixes

* **bench:** stream-bench accounting - token counts from usage, text events apart, finite-batch definition (RAD10) ([#302](https://github.com/audiagentic/bigcherry/issues/302)) ([ebc9d2d](https://github.com/audiagentic/bigcherry/commit/ebc9d2d8e89a9ed6941c3c034c910f5dde7e00f2))
* **build:** give each component its own ccache launcher, not just the engine ([#380](https://github.com/audiagentic/bigcherry/issues/380)) ([86163f8](https://github.com/audiagentic/bigcherry/commit/86163f8930c90991db8a40a6e587131de7888d80))
* **build:** radiance builds pin hipcc, HIP compiler and ROCm runtime to the selected SDK (RCS11) ([#524](https://github.com/audiagentic/bigcherry/issues/524)) ([13ab746](https://github.com/audiagentic/bigcherry/commit/13ab746cae6b5d4c4957e2d05c240587400379f2))
* **campaign:** a sidecar that exits on its own after a clean run is not a failure ([#568](https://github.com/audiagentic/bigcherry/issues/568)) ([b0e1057](https://github.com/audiagentic/bigcherry/commit/b0e1057d288254ffe25fcbcd7883f2783b479bc6))
* **campaign:** create the KL reference directory before recording (MEN11) ([#256](https://github.com/audiagentic/bigcherry/issues/256)) ([49adf5d](https://github.com/audiagentic/bigcherry/commit/49adf5d5906d2b558ddd88e0415bc2f9be4d20f9))
* **campaign:** radiance helpers select their card with ROCR and HIP index 0 (MEN11) ([#248](https://github.com/audiagentic/bigcherry/issues/248)) ([6cadf9f](https://github.com/audiagentic/bigcherry/commit/6cadf9f2e701d85cee1db37980eac74c359179f1))
* **ci:** run radiance-build on push to main so PR caches actually share ([#377](https://github.com/audiagentic/bigcherry/issues/377)) ([fb2a871](https://github.com/audiagentic/bigcherry/commit/fb2a871ed0882f879f5f558f1550a351cb243e22))
* **ci:** wire ccache into the radiance build to stop full from-scratch recompiles ([#374](https://github.com/audiagentic/bigcherry/issues/374)) ([e7f579c](https://github.com/audiagentic/bigcherry/commit/e7f579cff31fb2775836fd1a50065a26b01d9bd2))
* **core:** take the work root from the host file when the environment has none ([#383](https://github.com/audiagentic/bigcherry/issues/383)) ([bf5ab6e](https://github.com/audiagentic/bigcherry/commit/bf5ab6e75e4cf8a5303922926bb392afc9ca5edd))
* **hardware:** AMD discovery reads amd-smi 26.x gpu_data and exact sysfs VRAM ([#518](https://github.com/audiagentic/bigcherry/issues/518)) ([9257168](https://github.com/audiagentic/bigcherry/commit/92571683ce3c4fec32ea6f5c79b7d55ed149dfea))
* host values expand ${VAR} (work-root ${HOME}/...), scans run once per PR ([#405](https://github.com/audiagentic/bigcherry/issues/405)) ([09195ae](https://github.com/audiagentic/bigcherry/commit/09195aecad896c7da69d84e11ee9580db2021c60))
* **lab:** helper-kld control arm gets the 44 GiB host pool the R9700-alone layout needs (MEN11) ([#257](https://github.com/audiagentic/bigcherry/issues/257)) ([68d63b0](https://github.com/audiagentic/bigcherry/commit/68d63b069e5cef7a347281a9963db68be130d18f))
* **lab:** helper-kld thresholds from the first two measured lab runs (MEN11) ([#259](https://github.com/audiagentic/bigcherry/issues/259)) ([0419ff1](https://github.com/audiagentic/bigcherry/commit/0419ff13ef10e3facee93b3fc1fe48aaa4c62412))
* **lab:** quick-ab compares a new binary's second run, not its first ([6084541](https://github.com/audiagentic/bigcherry/commit/60845417794e252417ef428f2cd2fa7ca462fa04))
* **lab:** quick-ab runs four arms so a new binary's first decode is not what gets compared; PA44 - 1281 slice record ([7c0f903](https://github.com/audiagentic/bigcherry/commit/7c0f903706a06392c7d681e24427016286307114))
* **patch:** 1281 - the MoE kernel edit's guard keeps its indent (without it the guard matches upstream's own line and the edit is skipped); test checks the barrier after the clear ([8572439](https://github.com/audiagentic/bigcherry/commit/8572439f7fc5400882a11955bfee4e327c7679b7))
* **patch:** 1361 puts its second-arena helpers in 1340's own header (the anchor moved there with the 1340 refactor) ([00e7bd1](https://github.com/audiagentic/bigcherry/commit/00e7bd1a3f1b96bba389b2c9c57214d6f13b54c1))
* **patch:** 1362 pads the pooled-block count too, so Qwen4Exp prompt batches reuse the graph ([06249b4](https://github.com/audiagentic/bigcherry/commit/06249b4d525d12bf584d0cd4436056232b2e5412))
* **patch:** reject 1362_kv_pad_prompt - graph reuse brings no prefill gain ([4cf9483](https://github.com/audiagentic/bigcherry/commit/4cf9483f77ecda11ddc2af3d1c890a33cac9dbba))
* **patch:** reject 1362_kv_pad_prompt - the graph is reused but prefill does not get faster (QFP53) ([546bd9b](https://github.com/audiagentic/bigcherry/commit/546bd9b7d8e6769267cb10f80f0b3d4040d49bae))
* **patch:** shelve 1356 and 1360 as evaluated (owner decision); QFP41 and QFP49 closed; main ruleset prepared for the owner (PA46) ([a0b7396](https://github.com/audiagentic/bigcherry/commit/a0b739620d730ee811bd095ed8fb7aa0aadc2a0b))
* **patch:** shelve 1356 and 1360 as evaluated; close QFP41 and QFP49 ([ebcaa69](https://github.com/audiagentic/bigcherry/commit/ebcaa69c988a7bf46b563d8d146994c0dc9c93ce))
* **patch:** stabilize Qwen4Exp k-pool padding in 1362 ([de88443](https://github.com/audiagentic/bigcherry/commit/de88443dfcb3f3532c45c5146d88a0ca9e3ea951))
* **radiance:** combined-step chunk poller always polls (RAD42 no-tail hang) ([#520](https://github.com/audiagentic/bigcherry/issues/520)) ([f4dd959](https://github.com/audiagentic/bigcherry/commit/f4dd959b2fd3edd4975f7a97364babc50a883b89))
* **radiance:** core tests after the 1.8.0 bump and a CI job that runs them ([#305](https://github.com/audiagentic/bigcherry/issues/305)) ([ec24034](https://github.com/audiagentic/bigcherry/commit/ec24034a271e6e7278d8ea600de3bce641e8a4fd))
* **radiance:** Flash-Next launcher starts the XTX helpers and uses the current best settings ([#392](https://github.com/audiagentic/bigcherry/issues/392)) ([450b36f](https://github.com/audiagentic/bigcherry/commit/450b36f4db50e0154fa6da9a53c8242846e4f95e))
* **radiance:** libr3 unit wrappers include their unit by relative path ([#385](https://github.com/audiagentic/bigcherry/issues/385)) ([1e0efac](https://github.com/audiagentic/bigcherry/commit/1e0efac6cf049a13325a14fdb42b18b1e562c224))
* **radiance:** placement simulator review fixes (RHP07-01) ([#294](https://github.com/audiagentic/bigcherry/issues/294)) ([5aeba08](https://github.com/audiagentic/bigcherry/commit/5aeba0869767750ffb0df2ba0cd82e08a9c3f50a))
* **radiance:** qwen27b-2xtx runs with 3 speculative draft tokens (single-stream decode 48 -&gt; 96.7 tok/s) ([#590](https://github.com/audiagentic/bigcherry/issues/590)) ([5c88f5c](https://github.com/audiagentic/bigcherry/commit/5c88f5c38ca8cdf27836c81c25ba17924b7264b6))
* **radiance:** r3_moe_worker replay runs the production bootstrap again ([#565](https://github.com/audiagentic/bigcherry/issues/565)) ([6eb31a7](https://github.com/audiagentic/bigcherry/commit/6eb31a708b92cefae2f90afed727e0638a449a50))
* **radiance:** rad0009 reads bc-serve's nested values.engine; test against a real bc-serve manifest and radiance's real option table ([#526](https://github.com/audiagentic/bigcherry/issues/526)) ([a234b35](https://github.com/audiagentic/bigcherry/commit/a234b35f91f28ee343faaf1e8ceb7f47122f3f70))
* **radiance:** RAD46 accurate gfx1030 rows kernels, selected per stage by request rows ([#577](https://github.com/audiagentic/bigcherry/issues/577)) ([5bcb0b0](https://github.com/audiagentic/bigcherry/commit/5bcb0b006cd0866500f733ba7691a3a810d52133))
* **radiance:** the burst-trace activation marker matches the line the plugin prints; THA34 records the HI17 test red on main ([#539](https://github.com/audiagentic/bigcherry/issues/539)) ([7c83538](https://github.com/audiagentic/bigcherry/commit/7c835384d3202660dcc3a6510b36b3217acf28d9))
* **release:** .release-please-manifest.json had committed conflict markers ([#363](https://github.com/audiagentic/bigcherry/issues/363)) ([3bf24e3](https://github.com/audiagentic/bigcherry/commit/3bf24e3d3361017c8e35a9ea1b00af5492a89301))
* **release:** add resumable release phases ([1c8239b](https://github.com/audiagentic/bigcherry/commit/1c8239ba72d36d6a630ff3957e7ce580e42008a9))
* **release:** bc-platform back to 1.0.1; its next release is 1.1.0 ([b4a4b77](https://github.com/audiagentic/bigcherry/commit/b4a4b77ed349da996cc7d17a328f371683f450c9))
* **release:** concise reviewed Radiance release notes ([#566](https://github.com/audiagentic/bigcherry/issues/566)) ([ccd5665](https://github.com/audiagentic/bigcherry/commit/ccd5665827c64f48518840593b7a4ae5ea8fa4f1))
* **release:** engine release notes no longer count for the platform release line ([#564](https://github.com/audiagentic/bigcherry/issues/564)) ([23f8d1e](https://github.com/audiagentic/bigcherry/commit/23f8d1e59942f2f1148210234a7a3bd5fdf33b8e))
* **release:** expose unpin and PR release flow ([ef3755e](https://github.com/audiagentic/bigcherry/commit/ef3755e3fb965eb333d8090dce5e46f5106b24bc))
* **release:** make publish dry-run concrete ([ea4e225](https://github.com/audiagentic/bigcherry/commit/ea4e2259666e3c37e2ea9e220c5ada045e80a769))
* **release:** merge release record through a pull request ([0481b19](https://github.com/audiagentic/bigcherry/commit/0481b19e89fcec57877e6aeb715441b5a4985cb8))
* **release:** patch-promote moves a promoted patch out of every other patch set (MEN26) ([#543](https://github.com/audiagentic/bigcherry/issues/543)) ([499db6e](https://github.com/audiagentic/bigcherry/commit/499db6e389ea38647a4d1dedf3cac313ed6cfe54))
* **release:** pin version in release-please config ([92e9cd9](https://github.com/audiagentic/bigcherry/commit/92e9cd9059a9e6a157b5faa3272d9fa6d97e7796))
* **release:** pin-release goes through pull requests and sets the package version in the release-please config ([53c8607](https://github.com/audiagentic/bigcherry/commit/53c86078f69c1579dd9ca246a3af1eddacad718e))
* **release:** pin-release names a release version from a squash-merged notes commit ([#297](https://github.com/audiagentic/bigcherry/issues/297)) ([5be0df2](https://github.com/audiagentic/bigcherry/commit/5be0df27be9a51da81f3449b8e7bdefc65575451))
* **release:** radiance compile gate configures with the build platform's compilers and options ([#262](https://github.com/audiagentic/bigcherry/issues/262)) ([7ec642d](https://github.com/audiagentic/bigcherry/commit/7ec642d7ba6e8fee0f437701db067381dee6c3e8))
* **release:** reject conflicting release-as before writing notes ([9b75926](https://github.com/audiagentic/bigcherry/commit/9b75926710838425b6f9485a732c4c9b1559c580))
* **release:** release-please acts as a real account, not GITHUB_TOKEN ([#362](https://github.com/audiagentic/bigcherry/issues/362)) ([5a1723d](https://github.com/audiagentic/bigcherry/commit/5a1723d8d6aa815882f497a012aefb844d939c1d))
* **release:** report post-tag notes as complete in dry run ([1d031af](https://github.com/audiagentic/bigcherry/commit/1d031af4845231d99ac1773c723a85003514d191))
* **release:** restore bc-platform to 1.0.1 after the mistaken 11552.0.0 release ([bb1884c](https://github.com/audiagentic/bigcherry/commit/bb1884c950008b5223b7bffb54c4eb2603c10866))
* **release:** resume cleanly after release tag exists ([bf74c98](https://github.com/audiagentic/bigcherry/commit/bf74c989fd90fbf7e2ee5d6bfecb8ed3aad6e7d3))
* **release:** select previous tag across release families ([a28aa21](https://github.com/audiagentic/bigcherry/commit/a28aa217ba3b12d27ddb89220015e5ab0589a1c3))
* **release:** show current manifest on completed dry runs ([7bfe6d5](https://github.com/audiagentic/bigcherry/commit/7bfe6d526fcec8423cedadda610c478251718288))
* **release:** tag pins in pin-release, one release-record key, pull fetches tags ([#264](https://github.com/audiagentic/bigcherry/issues/264)) ([d0a4447](https://github.com/audiagentic/bigcherry/commit/d0a44476be8c29ee8fe2a25cf29428b7fef6f612))
* **release:** the readable-tag push runs as the release PAT, which needs the Workflows permission ([#563](https://github.com/audiagentic/bigcherry/issues/563)) ([9fce55e](https://github.com/audiagentic/bigcherry/commit/9fce55ebc3e0fbda81195caf173c0993fa1ea613))
* **release:** validate release PR and clear release-as ([58f7b8a](https://github.com/audiagentic/bigcherry/commit/58f7b8a3c5d59245fde3926cece8b76606fdce2c))
* **security:** redact benchmark credentials and track repository privacy cleanup ([#544](https://github.com/audiagentic/bigcherry/issues/544)) ([ce04557](https://github.com/audiagentic/bigcherry/commit/ce045574b7b1877937830ed94c03765792da0a66))
* **tests:** repair the eight standing test failures on main ([#395](https://github.com/audiagentic/bigcherry/issues/395)) ([59faa2f](https://github.com/audiagentic/bigcherry/commit/59faa2fc9b0dfb3b4563402e623d47be971b7ab9))
* **tooling:** gpu-power setup messages: spaced steps, pasteable blocks ([#459](https://github.com/audiagentic/bigcherry/issues/459)) ([e52d50b](https://github.com/audiagentic/bigcherry/commit/e52d50ba1a73ccf7770c431f5552701746418956))
* restore the work-root paths a redaction had renamed to the cache-root variable ([#399](https://github.com/audiagentic/bigcherry/issues/399)) ([3d9430a](https://github.com/audiagentic/bigcherry/commit/3d9430a2881bc73cbdc0cfbcd5541f14d64d0bf5))
* **workspace:** block cleanup when any checkout has a lease (WSL03) ([#408](https://github.com/audiagentic/bigcherry/issues/408)) ([36fd60a](https://github.com/audiagentic/bigcherry/commit/36fd60add833696b8346ec99fc84a0a44a5eb1d1))
* **workspace:** harden harvest per GPT review; RCS10 stream-derived settings note ([#313](https://github.com/audiagentic/bigcherry/issues/313)) ([526a7d4](https://github.com/audiagentic/bigcherry/commit/526a7d4c25732fd3497dfc3f401231608bee1a04))


### Performance

* **ci:** trial bounded HIP compile concurrency with Ninja timings ([#586](https://github.com/audiagentic/bigcherry/issues/586)) ([83447c3](https://github.com/audiagentic/bigcherry/commit/83447c34567651fa6af90f61dbe3fdaa8a77530b))
* **radiance:** few-rows lane kernel 2x on gfx1030 (RAD23) ([#479](https://github.com/audiagentic/bigcherry/issues/479)) ([8455035](https://github.com/audiagentic/bigcherry/commit/84550350e14be4934345061ae127d99b5090903a))
* **radiance:** few-rows lane kernel without the accumulator spill, up to 2x on large 6900 XT tails (RAD23) ([#481](https://github.com/audiagentic/bigcherry/issues/481)) ([25a0cd9](https://github.com/audiagentic/bigcherry/commit/25a0cd9e33ae02d034158bd64d65af380fbe7e53))
* **radiance:** Flash-Next helpers own the hottest experts (RAD06) ([#272](https://github.com/audiagentic/bigcherry/issues/272)) ([45dd5ac](https://github.com/audiagentic/bigcherry/commit/45dd5acf89264402ac1f2efd6073a6a19056ce9d))
* **radiance:** fuse injection into the quant kernel, the real bottleneck (RAD17) ([#378](https://github.com/audiagentic/bigcherry/issues/378)) ([644bf0e](https://github.com/audiagentic/bigcherry/commit/644bf0e893597536598d4b7dc5b1356854c5648b))
* **radiance:** gated quantise between gate/up and down bounded by the route count (R3_MOE_WORKER_LANE_QUANT, RAD23) ([#484](https://github.com/audiagentic/bigcherry/issues/484)) ([1d74b12](https://github.com/audiagentic/bigcherry/commit/1d74b1206a1f7cdb8c888858b803d3d40cbc2a4b))
* **radiance:** gfx1030 few-rows MoE kernel on fp16 dot2, double-buffered (RAD23) ([#486](https://github.com/audiagentic/bigcherry/issues/486)) ([5798ec8](https://github.com/audiagentic/bigcherry/commit/5798ec88b0924c6caa80236cae88c76e526768ec))
* **radiance:** helper MoE GEMM tuning on gfx1100 - narrow down tile, request histogram, form/tile pins (RAD06) ([#273](https://github.com/audiagentic/bigcherry/issues/273)) ([c1352b9](https://github.com/audiagentic/bigcherry/commit/c1352b942383e0a85570c66441b890255a513520))
* **radiance:** RAD47 - gfx1100 MXFP4 GEMM rows: tiled from 17 rows up (27B 4 streams +27%, 6 streams +37%) ([#596](https://github.com/audiagentic/bigcherry/issues/596)) ([6195907](https://github.com/audiagentic/bigcherry/commit/6195907289734ba42f78a18e3962827b174e67ad))
* **radiance:** the helper-row combine goes chunk by chunk (protocol v22, RAD42) ([#497](https://github.com/audiagentic/bigcherry/issues/497)) ([d6647a3](https://github.com/audiagentic/bigcherry/commit/d6647a35f5074bf3bf8ca38edf039de907562590))
* **radiance:** the route histogram lives in pinned host memory, counted in LDS (RHP02) ([#500](https://github.com/audiagentic/bigcherry/issues/500)) ([7a40358](https://github.com/audiagentic/bigcherry/commit/7a4035827811bc97c0a74494fcc9719426892f06))


### Reverts

* RAD01 PR 2 engine-explicit registry ([#213](https://github.com/audiagentic/bigcherry/issues/213)) - offline-patch CI failed; merged in error ([#214](https://github.com/audiagentic/bigcherry/issues/214)) ([82434de](https://github.com/audiagentic/bigcherry/commit/82434de3b99bfb1979520fcfc9b722e391a6b8ef))

## [1.3.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.2.0...bc-platform-1.3.0) (2026-10-21)


### New and changed

* **bench:** engine counters per round and the small-lane row limit A/B (RAD10-02) ([#303](https://github.com/audiagentic/bigcherry/issues/303)) ([120f850](https://github.com/audiagentic/bigcherry/commit/120f850c7070e9bb0891de69ed87262fafdc3aee))
* **bench:** stream-bench, concurrent streaming completions (RAD10-01) ([#300](https://github.com/audiagentic/bigcherry/issues/300)) ([6d450d6](https://github.com/audiagentic/bigcherry/commit/6d450d62e0d323e6bfb2aff0f4e05434baa1876c))
* **build:** engine-aware build context, GPU-target option and default binary (RAD01 PR 4) ([#220](https://github.com/audiagentic/bigcherry/issues/220)) ([7a88895](https://github.com/audiagentic/bigcherry/commit/7a88895c504fac8d5bebfa1f65d2b2761b4fa46e))
* **build:** lanes build the engine's runtime and components; build identity binds them (RAD01 PR 8b) ([#225](https://github.com/audiagentic/bigcherry/issues/225)) ([cfdd9cb](https://github.com/audiagentic/bigcherry/commit/cfdd9cb95d41658708ac4b0d3b637d1c56a26114))
* **campaign:** engine acceptance against stored baselines; stored KLD references (MEN17) ([#269](https://github.com/audiagentic/bigcherry/issues/269)) ([8e3e5ab](https://github.com/audiagentic/bigcherry/commit/8e3e5abbe2710c2d3a1c6bcc1b14b2c4e0f412c0))
* **campaign:** engine adapters and sidecar processes for server A/B; radiance helper layout (MEN11) ([#247](https://github.com/audiagentic/bigcherry/issues/247)) ([9b99b35](https://github.com/audiagentic/bigcherry/commit/9b99b35293dedf442bcae1f97210f3a40e73e51e))
* **campaign:** KLD through the server harness, component-setting evidence, radiance lab scripts retired (MEN11) ([#255](https://github.com/audiagentic/bigcherry/issues/255)) ([76279df](https://github.com/audiagentic/bigcherry/commit/76279df854850ee4faac6a858b611eb165257756))
* **campaign:** RAM-only CPU smoke test per engine, first phase of pin-bump (MEN15) ([#258](https://github.com/audiagentic/bigcherry/issues/258)) ([f8b514b](https://github.com/audiagentic/bigcherry/commit/f8b514b0fd1311748faf18e670f4d905bfec2c77))
* **campaign:** server A/B names its engine; first Radiance A/B through ab-benchmark (RAD01 PR 8c) ([#226](https://github.com/audiagentic/bigcherry/issues/226)) ([2052122](https://github.com/audiagentic/bigcherry/commit/2052122aed40f2009c971103ec192a65e84810a9))
* **check:** TR14.STRING_LITERAL_NEWLINE, a string literal containing a real line break ([#304](https://github.com/audiagentic/bigcherry/issues/304)) ([d16f402](https://github.com/audiagentic/bigcherry/commit/d16f402fdad000940d4ab1dec9fc19f3c2909066))
* **config:** each engine declares its recipes; Radiance recipes (RAD01 PR 3) ([#219](https://github.com/audiagentic/bigcherry/issues/219)) ([e8ee8e5](https://github.com/audiagentic/bigcherry/commit/e8ee8e5f2c8e5fe739f87b792b1bd2dee9f2fb6f))
* **config:** runtime profiles carry a component-checked environment (RAD01 PR 6) ([#222](https://github.com/audiagentic/bigcherry/issues/222)) ([930b3ae](https://github.com/audiagentic/bigcherry/commit/930b3ae99120219bf500387ecb12acad21d56b0c))
* **experiment:** engine-neutral activation and KL quality evidence; radiance adapter (RAD01 PR 7) ([#223](https://github.com/audiagentic/bigcherry/issues/223)) ([5d7f649](https://github.com/audiagentic/bigcherry/commit/5d7f649d9217e815e9ea3d289d410ba5c173b615))
* **experiment:** KLD reports median, P99, P99.9 and top-1 agreement (RAD08) ([#249](https://github.com/audiagentic/bigcherry/issues/249)) ([9c6d9fe](https://github.com/audiagentic/bigcherry/commit/9c6d9fed0e775e1910bc9240ea0fa1acb7c354b7))
* **libr3:** checked runtime shared-memory layout_for(shape) beside the constexpr layout (RCS09-02) ([#321](https://github.com/audiagentic/bigcherry/issues/321)) ([bd1dd96](https://github.com/audiagentic/bigcherry/commit/bd1dd9669391760a2931268c6759599cebdb7e3d))
* **libr3:** expert width and every remaining expert-count site are runtime (RCS09-05b, 07) ([#328](https://github.com/audiagentic/bigcherry/issues/328)) ([f792f51](https://github.com/audiagentic/bigcherry/commit/f792f51e183abc63242effa3e07ac870780ee301))
* **libr3:** expert-backend contract with FP8 and W4 sizing and a capability probe (RCS05, RAD11) ([#317](https://github.com/audiagentic/bigcherry/issues/317)) ([5dc8fdc](https://github.com/audiagentic/bigcherry/commit/5dc8fdc370d47d21c93f0b42dc01c161a5b44450))
* **libr3:** FP8 decode GEMV for the small lane (RAD14) ([#331](https://github.com/audiagentic/bigcherry/issues/331)) ([09e3be7](https://github.com/audiagentic/bigcherry/commit/09e3be7deacf8c300b392f7da96263a0bbabb4ac))
* **libr3:** helper small-lane classes, protocol v13, lane A/B harness (RAD12) ([#314](https://github.com/audiagentic/bigcherry/issues/314)) ([7bdd08a](https://github.com/audiagentic/bigcherry/commit/7bdd08ae5abb5006ad34aa2060d91869c21d6cbc))
* **libr3:** the worker serves FP8 block-scaled experts through radiance's fp8a8 grouped GEMM (RAD13) ([#330](https://github.com/audiagentic/bigcherry/issues/330)) ([73794d0](https://github.com/audiagentic/bigcherry/commit/73794d05bd18b287a08b9a2fca25a0f321d17b6d))
* **patch:** engine-declared patch ID prefix; radiance patches become rad0001-rad0003 ([#232](https://github.com/audiagentic/bigcherry/issues/232)) ([3527b6a](https://github.com/audiagentic/bigcherry/commit/3527b6afae7e9e60e6f0168a81e6d2eac50590c4))
* **patch:** engine-explicit patch registry and pinned source (RAD01 PR 2) ([#216](https://github.com/audiagentic/bigcherry/issues/216)) ([b79de13](https://github.com/audiagentic/bigcherry/commit/b79de13f61c3f12fc7c8c7b367c814635dc02e55))
* **patch:** engine-explicit patch registry and pinned source, every caller migrated (RAD01 PR 2) ([#213](https://github.com/audiagentic/bigcherry/issues/213)) ([a1a557d](https://github.com/audiagentic/bigcherry/commit/a1a557de536815ba9c6a4f2d66b766d30f677f02))
* **radiance:** 16-byte accesses for the helper's activation copy and result write (R3_MOE_HELPER_VECIO, default on) (RAD06) ([#278](https://github.com/audiagentic/bigcherry/issues/278)) ([c06dd0a](https://github.com/audiagentic/bigcherry/commit/c06dd0a9b1c26ba40866158c663ae1c116947810))
* **radiance:** bc-gfx12 plugin - moe_gemm_q fp8a8 decode GEMV ahead of libr4d (RAD15) ([#355](https://github.com/audiagentic/bigcherry/issues/355)) ([92f76d9](https://github.com/audiagentic/bigcherry/commit/92f76d97eeb154e157cfd223d71f86e55bfcee4b))
* **radiance:** bump to radiance 1.8.0 (MEN12) ([#289](https://github.com/audiagentic/bigcherry/issues/289)) ([b3eabe1](https://github.com/audiagentic/bigcherry/commit/b3eabe1f2bad747e6094ba1323fc836520eb8327))
* **radiance:** decode-path logprob quality check (RAD15) ([#356](https://github.com/audiagentic/bigcherry/issues/356)) ([048551a](https://github.com/audiagentic/bigcherry/commit/048551a3f9311407fa7413831349273b5a5451d0))
* **radiance:** engine patches 0001-0003 as patch packages (RAD01 PR 1) ([#210](https://github.com/audiagentic/bigcherry/issues/210)) ([dd1fbdf](https://github.com/audiagentic/bigcherry/commit/dd1fbdf290a2b0448f1cb481a38874cf416c9bc1))
* **radiance:** f16 WMMA MoE GEMM in the helpers (R3_MOE_FP16, default on) + replay sweep harness (RAD06) ([#276](https://github.com/audiagentic/bigcherry/issues/276)) ([5fea8be](https://github.com/audiagentic/bigcherry/commit/5fea8be8b0a5e8ebef13a3fa0a06083ad8bc0440))
* **radiance:** few-rows kernel on the decode lane (R3_MOE_HELPER_ROWS_SMALL, default off, evaluated) (RAD06) ([#283](https://github.com/audiagentic/bigcherry/issues/283)) ([52457e2](https://github.com/audiagentic/bigcherry/commit/52457e2ea12a23aa3bd1bc775ece5a4ca919b19a))
* **radiance:** Flash-Next A/B, trace and lane configs (RAD06) ([#347](https://github.com/audiagentic/bigcherry/issues/347)) ([5b2ebfc](https://github.com/audiagentic/bigcherry/commit/5b2ebfc238dc7f3ca108f14b1b68f3d8acf440a1))
* **radiance:** fold the small lane's activation copy and table selection into the fused routing kernel (RAD06) ([#284](https://github.com/audiagentic/bigcherry/issues/284)) ([7d1d56a](https://github.com/audiagentic/bigcherry/commit/7d1d56a545b696500ca48829fd180c99f400d715))
* **radiance:** FP8 WMMA hc_read down-product validated correct on gfx1201 (RAD15) ([#359](https://github.com/audiagentic/bigcherry/issues/359)) ([362c382](https://github.com/audiagentic/bigcherry/commit/362c382cb53d2183412a8970880b1db988786cf6))
* **radiance:** fused small-lane routing (decode +5-8%), unprofiled critical-path trace, protocol version 12 (RAD06/RHP) ([#282](https://github.com/audiagentic/bigcherry/issues/282)) ([6b485c4](https://github.com/audiagentic/bigcherry/commit/6b485c4c8f809abcfd0fa6868211d8c8187d0af6))
* **radiance:** helper request capture/replay + GEMV_LARGE_ROWS (default off) (RAD06) ([#274](https://github.com/audiagentic/bigcherry/issues/274)) ([cec1316](https://github.com/audiagentic/bigcherry/commit/cec1316175b920fe8b4dc37cc136dc7cab17232e))
* **radiance:** helper trace wall clock, per-round trace report and the RAD10-02 findings ([#307](https://github.com/audiagentic/bigcherry/issues/307)) ([996ca9c](https://github.com/audiagentic/bigcherry/commit/996ca9cf2f204b6215c6ca9502ce3c2b97be29f7))
* **radiance:** kbench_step joins each graph instance to its timed geometry, leaves out vision, counts MTP per draft pass (RAD15 step 1) ([#351](https://github.com/audiagentic/bigcherry/issues/351)) ([1106a51](https://github.com/audiagentic/bigcherry/commit/1106a5169be3bffd792248aa5aade834c2a9abdb))
* **radiance:** libr3 as a declared engine component with typed runtime settings (RAD01 PR 5) ([#221](https://github.com/audiagentic/bigcherry/issues/221)) ([678dc96](https://github.com/audiagentic/bigcherry/commit/678dc96d8088754255fceac8ea3362bee54c953e))
* **radiance:** long-run tile split (R3_MOE_HELPER_MOE_LONG_ROWS, default off, evaluated) + counter/lab scripts (RAD06) ([#275](https://github.com/audiagentic/bigcherry/issues/275)) ([abaa59f](https://github.com/audiagentic/bigcherry/commit/abaa59fe9d2fea4d875058830ed1c6567f044876))
* **radiance:** MTP prefix-cache bisection tooling, rad0006 and 35B model page (RAD14) ([#332](https://github.com/audiagentic/bigcherry/issues/332)) ([9f08db6](https://github.com/audiagentic/bigcherry/commit/9f08db69ab48ff427814f7c28ce1aa10d103aeca))
* **radiance:** packed-f16 two-row FP8 decode GEMV is the FP8 default (RAD14) ([#338](https://github.com/audiagentic/bigcherry/issues/338)) ([f28517c](https://github.com/audiagentic/bigcherry/commit/f28517cdcbd1f25e2785a70bb6a6ee2d34ff4c87))
* **radiance:** per-layer cost-balanced helper ownership (R3_MOE_HELPER_BALANCE, default off, evaluated) (RAD06/RHP) ([#280](https://github.com/audiagentic/bigcherry/issues/280)) ([7e7caa0](https://github.com/audiagentic/bigcherry/commit/7e7caa0278f0ccef3b0517be59fcfa5ce0e2f0a5))
* **radiance:** port to radiance 1.7.0 - thin-hook rad0002, diagnostics in rad0004, plugins on ABI 17, natives ported (MEN12) ([#261](https://github.com/audiagentic/bigcherry/issues/261)) ([2d374d1](https://github.com/audiagentic/bigcherry/commit/2d374d183770cee668a240e2138a3b3cda886571))
* **radiance:** Qwen3.6-35B-A3B engine-alone stream baseline (RCS09 genericity check) ([#316](https://github.com/audiagentic/bigcherry/issues/316)) ([3553e63](https://github.com/audiagentic/bigcherry/commit/3553e63269c4faec7106410598478084f1210b35))
* **radiance:** R3_MOE_AHALF (default on), real-activation helper capture, replay sweep checksum (RAD06) ([#277](https://github.com/audiagentic/bigcherry/issues/277)) ([9fdbe49](https://github.com/audiagentic/bigcherry/commit/9fdbe495a0a14d0ad3f47da55d4c2767cff6125c))
* **radiance:** R9700 engine with two XTX expert helpers - GPU mailbox protocol, placement, decode GEMV (RAD02-RAD06, RAD09) ([#236](https://github.com/audiagentic/bigcherry/issues/236)) ([63cc952](https://github.com/audiagentic/bigcherry/commit/63cc952f5df67093a70e038c67a9d6185aac20bb))
* **radiance:** replay_hash cross-build bit-identity check for the worker (RCS05) ([#335](https://github.com/audiagentic/bigcherry/issues/335)) ([234c762](https://github.com/audiagentic/bigcherry/commit/234c7623f1c1cb6b976ce6588bdc509217f68b53))
* **radiance:** RHP07-01 host-only placement simulator and trace format ([#293](https://github.com/audiagentic/bigcherry/issues/293)) ([77ae21a](https://github.com/audiagentic/bigcherry/commit/77ae21af245e8b1da7ec7f4e62ea58a93cc41c29))
* **radiance:** shape harness - kbench_step.py and selection-table config ([#346](https://github.com/audiagentic/bigcherry/issues/346)) ([6485132](https://github.com/audiagentic/bigcherry/commit/64851326aa3691b3e47368927f675a7766c0270f))
* **radiance:** the engine's decode-sized activation staging joins the publish kernel (R3_MOE_HELPER_FUSESTAGE, default on) (RAD06) ([#285](https://github.com/audiagentic/bigcherry/issues/285)) ([2c7c170](https://github.com/audiagentic/bigcherry/commit/2c7c17080cea3ae16ec1ecaa8cb6c9a8c9e05dc9))
* **radiance:** validate the five libr3 helper settings with run evidence (RAD06) ([#288](https://github.com/audiagentic/bigcherry/issues/288)) ([8af8e58](https://github.com/audiagentic/bigcherry/commit/8af8e5826913b236d5abe96c8e9ca60894d4b0ff))
* **radiance:** W4 packed-f16 decode GEMV, parked as evaluated (RAD14) ([#345](https://github.com/audiagentic/bigcherry/issues/345)) ([09b6850](https://github.com/audiagentic/bigcherry/commit/09b6850c4dddfd23e7e34e9f7b249ea9d70b5795))
* **radiance:** wide FP8 decode GEMV (default for FP8), few-rows FP8 kernel, multi-row GEMV (evaluated), kernel-time replay tooling (RAD14) ([#337](https://github.com/audiagentic/bigcherry/issues/337)) ([a12b39a](https://github.com/audiagentic/bigcherry/commit/a12b39ab7f153e9b66c51d5dfa6dfd31621b2760))
* **release:** add pin-bump source compile phase ([dfafa45](https://github.com/audiagentic/bigcherry/commit/dfafa45b78d635285b775c0fc6eeddfd6579161d))
* **release:** native rewrite drift phase; pin-release confirm-then-run and release PR checks (MEN19) ([#271](https://github.com/audiagentic/bigcherry/issues/271)) ([20c2725](https://github.com/audiagentic/bigcherry/commit/20c27259c041372598adc72c7a65a01707e590f3))
* **release:** per-engine bump and audit gates; radiance component gate (MEN10 step f) ([#260](https://github.com/audiagentic/bigcherry/issues/260)) ([3cef62f](https://github.com/audiagentic/bigcherry/commit/3cef62f94079c9686049d942c1f064a0d063e8f6))
* **release:** pin-bump builds the bumped engine through its lane and smokes that build (MEN16) ([#268](https://github.com/audiagentic/bigcherry/issues/268)) ([91c4782](https://github.com/audiagentic/bigcherry/commit/91c47829e7a4ef481080bda02174d389ee48fc95))
* **release:** pin-bump runs only the bumped engine's patch tests (MEN24) ([#349](https://github.com/audiagentic/bigcherry/issues/349)) ([7647042](https://github.com/audiagentic/bigcherry/commit/76470429e25de15e607968f3b253e6090df336d6))
* **release:** pin-bump runs the source compile check as its own phase ([8ecb3c3](https://github.com/audiagentic/bigcherry/commit/8ecb3c395d7ec23836059c105b250ccbfcfdaaf5))
* **release:** radiance release line with upstream-as-major versions (MEN13) ([#252](https://github.com/audiagentic/bigcherry/issues/252)) ([1bd9b91](https://github.com/audiagentic/bigcherry/commit/1bd9b914f386ecff3100480b6ca067b689d1a87b))
* **tooling:** bigcherry remote run/status/wait for GPU-host lab runs (MEN18) ([#267](https://github.com/audiagentic/bigcherry/issues/267)) ([8a88eb3](https://github.com/audiagentic/bigcherry/commit/8a88eb345bded7edff218781cfaaed34917722c2))
* **workspace:** journalled quarantine, restore and purge of a harvested run's bulk (WSL03) ([#315](https://github.com/audiagentic/bigcherry/issues/315)) ([197a114](https://github.com/audiagentic/bigcherry/commit/197a1144b84661399aaf0b7e4e7dfdd06f6b16ae))
* **workspace:** managed work root - run manifest, run creation, read-only inventory, bigcherry run and clean (WSL01, WSL03 skeleton) ([#311](https://github.com/audiagentic/bigcherry/issues/311)) ([afe993d](https://github.com/audiagentic/bigcherry/commit/afe993da6026a959879c5b1f9d3aee02b1da9328))
* **workspace:** run harvest writes a hash-verified evidence bundle (WSL02) ([#312](https://github.com/audiagentic/bigcherry/issues/312)) ([cd2fea0](https://github.com/audiagentic/bigcherry/commit/cd2fea0db2ae2687dacfe46a91bd6a80718c7ff6))


### Fixes

* **bench:** stream-bench accounting - token counts from usage, text events apart, finite-batch definition (RAD10) ([#302](https://github.com/audiagentic/bigcherry/issues/302)) ([9187b97](https://github.com/audiagentic/bigcherry/commit/9187b97a176fec6c6fddf7c16da68c7f420c4726))
* **campaign:** create the KL reference directory before recording (MEN11) ([#256](https://github.com/audiagentic/bigcherry/issues/256)) ([e566184](https://github.com/audiagentic/bigcherry/commit/e566184084443bcda04f3ca73b4fbb98949fdf2a))
* **campaign:** radiance helpers select their card with ROCR and HIP index 0 (MEN11) ([#248](https://github.com/audiagentic/bigcherry/issues/248)) ([c95d49e](https://github.com/audiagentic/bigcherry/commit/c95d49e28013275ef7f7f4cb2da2dd947b336b85))
* **lab:** helper-kld control arm gets the 44 GiB host pool the R9700-alone layout needs (MEN11) ([#257](https://github.com/audiagentic/bigcherry/issues/257)) ([ffb3b83](https://github.com/audiagentic/bigcherry/commit/ffb3b835b112354835a47be8eefadfb87e3103d9))
* **lab:** helper-kld thresholds from the first two dev runs (MEN11) ([#259](https://github.com/audiagentic/bigcherry/issues/259)) ([5aedfc1](https://github.com/audiagentic/bigcherry/commit/5aedfc1b7f42c5bff4dc9510e5084f8efa43c53c))
* **radiance:** core tests after the 1.8.0 bump and a CI job that runs them ([#305](https://github.com/audiagentic/bigcherry/issues/305)) ([df3cfe7](https://github.com/audiagentic/bigcherry/commit/df3cfe743f60ebab3b8ea03647d63ac4c6ddb128))
* **radiance:** placement simulator review fixes (RHP07-01) ([#294](https://github.com/audiagentic/bigcherry/issues/294)) ([62a0348](https://github.com/audiagentic/bigcherry/commit/62a0348ed8af1acc807b115aa1140ce67a22057a))
* **release:** pin-release names a release version from a squash-merged notes commit ([#297](https://github.com/audiagentic/bigcherry/issues/297)) ([74922a4](https://github.com/audiagentic/bigcherry/commit/74922a4ec4548b026d0b7577c80ffbc841742477))
* **release:** radiance compile gate configures with the build platform's compilers and options ([#262](https://github.com/audiagentic/bigcherry/issues/262)) ([ae92195](https://github.com/audiagentic/bigcherry/commit/ae92195a6566da456dee31d29f6f87d592359448))
* **release:** tag pins in pin-release, one release-record key, pull fetches tags ([#264](https://github.com/audiagentic/bigcherry/issues/264)) ([6dc1788](https://github.com/audiagentic/bigcherry/commit/6dc17887235ae9674c7e05fa39fb81b9230c2c4c))
* **workspace:** harden harvest per GPT review; RCS10 stream-derived settings note ([#313](https://github.com/audiagentic/bigcherry/issues/313)) ([3a4de33](https://github.com/audiagentic/bigcherry/commit/3a4de33d7c92ffe22b8605f4950a1a15c81d4312))


### Performance

* **radiance:** Flash-Next helpers own the hottest experts (RAD06) ([#272](https://github.com/audiagentic/bigcherry/issues/272)) ([7284db3](https://github.com/audiagentic/bigcherry/commit/7284db35920279b7fde4ecc96295090e63ba4e20))
* **radiance:** helper MoE GEMM tuning on gfx1100 - narrow down tile, request histogram, form/tile pins (RAD06) ([#273](https://github.com/audiagentic/bigcherry/issues/273)) ([31ee442](https://github.com/audiagentic/bigcherry/commit/31ee44280d53ff926c612586b5204f3cc7bb1335))


### Reverts

* RAD01 PR 2 engine-explicit registry ([#213](https://github.com/audiagentic/bigcherry/issues/213)) - offline-patch CI failed; merged in error ([#214](https://github.com/audiagentic/bigcherry/issues/214)) ([3eaa178](https://github.com/audiagentic/bigcherry/commit/3eaa1781e21dd0fd2a5ba2f27f7d2ebd4f7b2670))

## [1.2.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.1.1...bc-platform-1.2.0) (2026-10-12)


### New and changed

* **patch:** keep the shelved 1361 and 1356 code on main (evaluated, default off) ([71d6f49](https://github.com/audiagentic/bigcherry/commit/71d6f498ef45c0423ca24664d677b028f6643784))
* **patch:** keep the shelved code on main - 1361 as an evaluated patch, 1356 with its lock attempt, harness draft-model mode ([8db3f9a](https://github.com/audiagentic/bigcherry/commit/8db3f9ab325de4637e0aafe52b09bcb354c89eca))


### Fixes

* **patch:** 1361 puts its second-arena helpers in 1340's own header (the anchor moved there with the 1340 refactor) ([bf01c91](https://github.com/audiagentic/bigcherry/commit/bf01c9116adaeabef8d297787bb33224d8592d38))

## [1.1.1](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.1.0...bc-platform-1.1.1) (2026-10-11)


### Fixes

* **patch:** shelve 1356 and 1360 as evaluated (owner decision); QFP41 and QFP49 closed; main ruleset prepared for the owner (PA46) ([ff10025](https://github.com/audiagentic/bigcherry/commit/ff10025d48e79e516c85e97c75a0bacc374e1fb9))
* **patch:** shelve 1356 and 1360 as evaluated; close QFP41 and QFP49 ([5d9c163](https://github.com/audiagentic/bigcherry/commit/5d9c1631c6989e6a85202a9fe17e6c64d2b8e3fa))
* **release:** add resumable release phases ([433b4f6](https://github.com/audiagentic/bigcherry/commit/433b4f6b77e9534d1a3b7bd6d012687feb23d015))
* **release:** expose unpin and PR release flow ([455fc46](https://github.com/audiagentic/bigcherry/commit/455fc46e14fa5a7ec6a75edf0ee4616ea6583b3a))
* **release:** make publish dry-run concrete ([8327953](https://github.com/audiagentic/bigcherry/commit/8327953d5b991c99a5bc6a66e4d116f7f845eb1e))
* **release:** merge release record through a pull request ([c719844](https://github.com/audiagentic/bigcherry/commit/c7198447497ac677c436a0d17d87889f7f3af611))
* **release:** pin version in release-please config ([b374c1b](https://github.com/audiagentic/bigcherry/commit/b374c1b8aa17d72f6e4cfad3f1dcc816c20b6c32))
* **release:** pin-release goes through pull requests and sets the package version in the release-please config ([af9f6a6](https://github.com/audiagentic/bigcherry/commit/af9f6a618b6bbfb28243d1c51503eed22231f61a))
* **release:** reject conflicting release-as before writing notes ([2b2ef35](https://github.com/audiagentic/bigcherry/commit/2b2ef35d7e5a39f8e0e4e6ac3b64e788317a03c2))
* **release:** report post-tag notes as complete in dry run ([2e44aef](https://github.com/audiagentic/bigcherry/commit/2e44aef984a0950c0fb1b08c0d8a44f5f5c18b45))
* **release:** resume cleanly after release tag exists ([59d7420](https://github.com/audiagentic/bigcherry/commit/59d74207291ddb9f9130b367c3e9f6cb1341ed51))
* **release:** select previous tag across release families ([23bf18c](https://github.com/audiagentic/bigcherry/commit/23bf18cdd0ec5c0063974bd7fe79797548b8b90e))
* **release:** show current manifest on completed dry runs ([3c8df01](https://github.com/audiagentic/bigcherry/commit/3c8df01dc4690f769d76f5e61bf2b9b7f7af7622))
* **release:** validate release PR and clear release-as ([5f2a1e4](https://github.com/audiagentic/bigcherry/commit/5f2a1e44c77c5771cca043fab62a1306b3c76175))

## [1.1.0](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.0.1...bc-platform-1.1.0) (2026-10-11)


### New and changed

* **patch:** 1330 keeps decode-sized batches on the dense path; evaluated, ub1024 not adopted at ctx 245760 ([#77](https://github.com/audiagentic/bigcherry/issues/77)) ([456d7eb](https://github.com/audiagentic/bigcherry/commit/456d7ebfd8f225d01abca667c7599ca207bc6728))
* **patch:** add opt-in prompt KV padding (1362) ([4d690b5](https://github.com/audiagentic/bigcherry/commit/4d690b5013183de60b3d93eac899388e39ad1a85))
* **patch:** cross-card sum on a transfer stream, default off (1360) ([#145](https://github.com/audiagentic/bigcherry/issues/145)) ([1542986](https://github.com/audiagentic/bigcherry/commit/154298622e9e75e024425be6badcbdd3472350d4))
* **patch:** evict only the stale Meta split-state cache entry (1358); reject 1328 expert offload ([#93](https://github.com/audiagentic/bigcherry/issues/93)) ([aadc5a3](https://github.com/audiagentic/bigcherry/commit/aadc5a3338eb622dd56ed1033ea87930cc443f7a))
* **patch:** keep one prompt batch queued ahead of the cards with an MTP drafter, default off (1359) ([#135](https://github.com/audiagentic/bigcherry/issues/135)) ([94736f1](https://github.com/audiagentic/bigcherry/commit/94736f1b6b1ebdbb799c4b5f04eee5794c7cb46f))
* **patch:** lock counters for the dispatch workers (1356), standalone HIP probes and prefill trace tools ([#129](https://github.com/audiagentic/bigcherry/issues/129)) ([82bdc03](https://github.com/audiagentic/bigcherry/commit/82bdc0300f765b0ba2098675d8219f028fad1609))
* **patch:** opt-in KV padding so prompt batches reuse the graph (1362) ([215424f](https://github.com/audiagentic/bigcherry/commit/215424f62e0dd19dc1e3487bd114e09dcb097305))
* **patch:** promote 1355_hc_post_gate_fuse ([#112](https://github.com/audiagentic/bigcherry/issues/112)) ([0a1a75a](https://github.com/audiagentic/bigcherry/commit/0a1a75aafb17e2c464e2b590884360386eeeb6b4))
* **patch:** promote 1356_meta_dispatch_workers ([#116](https://github.com/audiagentic/bigcherry/issues/116)) ([b1330d8](https://github.com/audiagentic/bigcherry/commit/b1330d8305d3b6c58085d32731a67f3547203c69))
* **patch:** promote 1357_moe_router_splitk ([#122](https://github.com/audiagentic/bigcherry/issues/122)) ([c5e8d6b](https://github.com/audiagentic/bigcherry/commit/c5e8d6bed639276db0040678b12cc29a6d8853c0))
* **patch:** promote 1358_meta_split_cache_local_evict ([#107](https://github.com/audiagentic/bigcherry/issues/107)) ([197ca50](https://github.com/audiagentic/bigcherry/commit/197ca504530f3f94f4b39e1169f5501278afb6e9))
* **patch:** promote 1359_prefill_pipeline ([#138](https://github.com/audiagentic/bigcherry/issues/138)) ([a9ebc43](https://github.com/audiagentic/bigcherry/commit/a9ebc432072ee1504d6482845efbd794c45c1b21))
* **patch:** split-K router GEMM for the MoE router, default off (1357) ([#92](https://github.com/audiagentic/bigcherry/issues/92)) ([ad84e71](https://github.com/audiagentic/bigcherry/commit/ad84e71594f1541cd84df59698f3bdd8e4f800af))
* **patch:** the prefill pipeline defaults on; its flag is an off switch (1359) ([#140](https://github.com/audiagentic/bigcherry/issues/140)) ([a976e32](https://github.com/audiagentic/bigcherry/commit/a976e32f7acdafcf18c5ced3dc35f71fd823cf9a))
* **profile:** Flash-Next switches on the split-K MoE router (1357) ([#126](https://github.com/audiagentic/bigcherry/issues/126)) ([1042e84](https://github.com/audiagentic/bigcherry/commit/1042e84d1fe0e943851c970eb28ca489b04bafad))
* **qfp43:** add DFlash acceptance input trace ([#78](https://github.com/audiagentic/bigcherry/issues/78)) ([a200912](https://github.com/audiagentic/bigcherry/commit/a200912123b2e4f11f13cbfc3047ce392b84f33a))


### Fixes

* **lab:** Flash-Next timing run sends its request through the chat template ([#124](https://github.com/audiagentic/bigcherry/issues/124)) ([ddefe0d](https://github.com/audiagentic/bigcherry/commit/ddefe0dd2f6a3a64393f33a7db2df3413827ee19))
* **lab:** quick-ab compares a new binary's second run, not its first ([a6a5eac](https://github.com/audiagentic/bigcherry/commit/a6a5eac8cffb8940ebe028168a8c321983c884f7))
* **lab:** quick-ab runs four arms so a new binary's first decode is not what gets compared; PA44 - 1281 slice record ([fad077c](https://github.com/audiagentic/bigcherry/commit/fad077c20431779ea19a4d69e9e216363dd25667))
* **patch:** 1281 - the MoE kernel edit's guard keeps its indent (without it the guard matches upstream's own line and the edit is skipped); test checks the barrier after the clear ([9e6be0a](https://github.com/audiagentic/bigcherry/commit/9e6be0a7168bc35dc14004fd264c0dd205371b49))
* **patch:** 1362 pads the pooled-block count too, so Qwen4Exp prompt batches reuse the graph ([30d3f1b](https://github.com/audiagentic/bigcherry/commit/30d3f1b2d6ef2b0ad5ed7e85109ed3125d07ac21))
* **patch:** b11552 - 1294 follows top-k's chunked row loop; 1333 anchors on the has_mixed decision alone ([9477827](https://github.com/audiagentic/bigcherry/commit/94778276bd17485a481f04f1ed4328f73309b0d1))
* **patch:** b11552 - 1321 and 1348 use set_embd_state for hidden-state rows; 1307's unary edit follows the contiguous branch; legacy-part tool ([142a0b8](https://github.com/audiagentic/bigcherry/commit/142a0b80866bb41c770937be43ecb18cf998ad11))
* **patch:** b11552 - 1337 state superseded, MoE cache experiments removed, 1338 test skipped until its rebuild (MET07) ([9fa5026](https://github.com/audiagentic/bigcherry/commit/9fa502648e4f00ea334d4f783750417edd8f275d))
* **patch:** b11552 - 1337 superseded by upstream [#29887](https://github.com/audiagentic/bigcherry/issues/29887) in the pin; 1338 parked until rebuilt on upstream's cache (MET07) ([6f1fe4f](https://github.com/audiagentic/bigcherry/commit/6f1fe4f6a077d47cc8d8b904a0d4972f9a22b141))
* **patch:** demote 1356_meta_dispatch_workers to evaluated (output race at 98K) ([#130](https://github.com/audiagentic/bigcherry/issues/130)) ([1ce33a5](https://github.com/audiagentic/bigcherry/commit/1ce33a5dbd43dee43d847129b524d876ac5c4b4a))
* **patch:** stabilize Qwen4Exp k-pool padding in 1362 ([0c18af2](https://github.com/audiagentic/bigcherry/commit/0c18af263cb1cc3a55b842d8f6e501283b656bdd))
* **release:** bc-platform back to 1.0.1; its next release is 1.1.0 ([1519efd](https://github.com/audiagentic/bigcherry/commit/1519efdbe63b235287a1c0d3d8d76f45eaf10e45))
* **release:** pin-release takes the release PR of its own component only ([c5107c7](https://github.com/audiagentic/bigcherry/commit/c5107c776d5dc5fcaf822eb0e2035e4f88cb6440))
* **release:** release notes list patches under engines/llamacpp/patches, not the pre-move patches/ directory ([ebe3527](https://github.com/audiagentic/bigcherry/commit/ebe35277bc7e91158057e5def23c26738b623427))
* **release:** restore bc-platform to 1.0.1 after the mistaken 11552.0.0 release ([d4bc138](https://github.com/audiagentic/bigcherry/commit/d4bc138d59903f47da3cf245eed3f4553857070c))


### Performance

* **patch:** registry and contracts read once per unchanged tree; shared production-source helper for mechanics tests ([e8224c7](https://github.com/audiagentic/bigcherry/commit/e8224c777532e2132a3dd84a75b1f4dda69bf366))


### Maintenance

* release notes bc-llamacpp-11552.0.0 ([d4912ed](https://github.com/audiagentic/bigcherry/commit/d4912ed917b6b37319cf0e8104cc805dd555ca99))

## [1.0.1](https://github.com/audiagentic/bigcherry/compare/bc-platform-1.0.0...bc-platform-1.0.1) (2026-10-09)


### Fixes

* engine-bench stops a production llama.cpp build with SIGINT and reports an unclean stop ([#102](https://github.com/audiagentic/bigcherry/issues/102)) ([b65e52f](https://github.com/audiagentic/bigcherry/commit/b65e52faf1f34bb053e45674ccf25be3dc3bbe13))

## 1.0.0 (2026-10-09)


### New and changed

* engine registry for per-engine patch, overlay and vendor locations ([#87](https://github.com/audiagentic/bigcherry/issues/87)) ([c9a8c58](https://github.com/audiagentic/bigcherry/commit/c9a8c58eab5e86b5e6122e5d62c17a799949b8e4))
* engine serve specification and engine-neutral server runner (MEN03) ([#90](https://github.com/audiagentic/bigcherry/issues/90)) ([b72b150](https://github.com/audiagentic/bigcherry/commit/b72b1504e06656e86c89ca3dc730a0cad136d230))
* engine-bench measures any declared engine with one result record (MEN03) ([#99](https://github.com/audiagentic/bigcherry/issues/99)) ([f5176c1](https://github.com/audiagentic/bigcherry/commit/f5176c1d9e1926605fa41f5680e27df2cefef019))
* **lab:** cross-engine quality check through the OpenAI API (MEN05) ([#89](https://github.com/audiagentic/bigcherry/issues/89)) ([4968569](https://github.com/audiagentic/bigcherry/commit/4968569537be30e0baa5faa36ef8092011915141))
* **lab:** radiance source build script, MEN01 source findings ([#82](https://github.com/audiagentic/bigcherry/issues/82)) ([7e85160](https://github.com/audiagentic/bigcherry/commit/7e851605808502c8678721170d32737bd68a9a67))
* **patch:** add QFP41 meta dispatch workers ([#56](https://github.com/audiagentic/bigcherry/issues/56)) ([df52fe6](https://github.com/audiagentic/bigcherry/commit/df52fe60850f9af9397c14af7edc906d7e39bc30))
* **patch:** fuse QFP35 HC post gate ([#54](https://github.com/audiagentic/bigcherry/issues/54)) ([4707efe](https://github.com/audiagentic/bigcherry/commit/4707efedefad20aeef6b11aab8421fe5da1f4bc0))
* **patch:** promote host-timing, MTP prompt timing and fusion-bisect diagnostics (1319, 1320, 1325, 1342, 1346) ([#8](https://github.com/audiagentic/bigcherry/issues/8)) ([1248ec4](https://github.com/audiagentic/bigcherry/commit/1248ec4b46f56f5236ea4001a5775c5048796772))
* per-engine release lines (bc-llamacpp, bc-platform) with readable engine-build tags (MEN09) ([#91](https://github.com/audiagentic/bigcherry/issues/91)) ([f9288eb](https://github.com/audiagentic/bigcherry/commit/f9288ebe26e60ff4a0efdb2b32c9e9bd91e6bcb5))
* promotion gates accept the profile-evidence tier; patch-promote writes its record and runs the gates in the slice ([#98](https://github.com/audiagentic/bigcherry/issues/98)) ([3b3e08e](https://github.com/audiagentic/bigcherry/commit/3b3e08e471f589c13c14588e543da126b26ff1fc))


### Fixes

* **lab:** cross-engine quality run gives each arm its own port ([#95](https://github.com/audiagentic/bigcherry/issues/95)) ([8a784c2](https://github.com/audiagentic/bigcherry/commit/8a784c239a25c110bef3e7c58eef29773949a39e))
* patch-promote keeps the comments in the production patch list ([#96](https://github.com/audiagentic/bigcherry/issues/96)) ([dc1949c](https://github.com/audiagentic/bigcherry/commit/dc1949cda38c75e4532d982d28d73c1a9c02b984))
* **patch:** 1293 superseded by 1326 (neutral at b11474); reference-lane results, ledger events ([#80](https://github.com/audiagentic/bigcherry/issues/80)) ([958da27](https://github.com/audiagentic/bigcherry/commit/958da27d67d768819a299b9442f64b42aa30d5d4))

## Changelog: BigCherry platform

Shared tooling (patch engine, lab queue, CI, slices, planning). Engine release lines keep their own changelog
under `engines/<engine>/`. Releases before the split are in `engines/llamacpp/CHANGELOG.md`.
