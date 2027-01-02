# Changelog

## [2140.10.2](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2140.10.1...bc-radiance-2140.10.2) (2027-01-02)


### Performance

* **radiance:** skip empty half tiles in the NemoChonk prompt down projection from 1792 token rows (NCK23) ([#4232](https://github.com/audiagentic/bigcherry/issues/4232)) ([982745a](https://github.com/audiagentic/bigcherry/commit/982745a1fc937996df3225c9cc612666fd0d53e2))

## [2140.10.1](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2140.10.0...bc-radiance-2140.10.1) (2027-01-02)


### Fixes

* **radiance:** a helper's code preload skips closed libraries (ENG29) ([#4229](https://github.com/audiagentic/bigcherry/issues/4229)) ([b0144e6](https://github.com/audiagentic/bigcherry/commit/b0144e69b8085cfe78d8e9e5d18b3ac485e686ee))


### Performance

* **radiance:** start the paired down projection at 16 token rows on NemoChonk XTX ranks (NCK23) ([#4230](https://github.com/audiagentic/bigcherry/issues/4230)) ([2652bde](https://github.com/audiagentic/bigcherry/commit/2652bde8251f33f396235998471063ce292c1bc7))

## [2140.10.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2140.9.3...bc-radiance-2140.10.0) (2027-01-02)


### New and changed

* **layouts:** run the Flash-Next helpers inside the engine (ENG29) ([#4219](https://github.com/audiagentic/bigcherry/issues/4219)) ([fa8f146](https://github.com/audiagentic/bigcherry/commit/fa8f146e3230b94204f11090a0e3a1b96c6c5e89))

## [2140.9.3](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2140.9.2...bc-radiance-2140.9.3) (2027-01-02)


### Fixes

* **radiance:** report forced expert moves in both helper modes (ENG29) ([#4215](https://github.com/audiagentic/bigcherry/issues/4215)) ([c2a1e60](https://github.com/audiagentic/bigcherry/commit/c2a1e602a784c9fab8332ac0f266449c6a134992))
* **serving:** refuse invalid model, lane and config inputs early (RSC74) ([#4216](https://github.com/audiagentic/bigcherry/issues/4216)) ([bbb1bcd](https://github.com/audiagentic/bigcherry/commit/bbb1bcd009784962b9865e561ebdee7e2bae9c54))

## [2140.9.2](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2140.9.1...bc-radiance-2140.9.2) (2027-01-02)


### Fixes

* **serving:** report and name helpers that run inside the engine (ENG29) ([#4204](https://github.com/audiagentic/bigcherry/issues/4204)) ([5d75b7f](https://github.com/audiagentic/bigcherry/commit/5d75b7f33f689390b8de75f2cd24c41df84e43b5))

## [2140.9.1](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2140.9.0...bc-radiance-2140.9.1) (2027-01-02)


### Fixes

* **serving:** one memory plan for helpers inside the engine (ENG29) ([#4202](https://github.com/audiagentic/bigcherry/issues/4202)) ([82d6b1c](https://github.com/audiagentic/bigcherry/commit/82d6b1ca69e0577bdf1ad9c028af5687a6e9c6db))

## [2140.9.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2140.8.0...bc-radiance-2140.9.0) (2027-01-02)


### New and changed

* **moe-remote:** run the expert helpers inside the engine (ENG29) ([#4200](https://github.com/audiagentic/bigcherry/issues/4200)) ([db136bc](https://github.com/audiagentic/bigcherry/commit/db136bc64ec45d739f3a40d71640f03a105944da))

## [2140.8.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2140.7.2...bc-radiance-2140.8.0) (2027-01-02)


### New and changed

* **patch:** promote rad0155_expert_split ([#4196](https://github.com/audiagentic/bigcherry/issues/4196)) ([16da863](https://github.com/audiagentic/bigcherry/commit/16da86384a32ca6389129e8559c3873dee7f7938))

## [2140.7.2](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2140.7.1...bc-radiance-2140.7.2) (2026-12-30)


### Fixes

* **radiance:** preserve latent INT8 rows and stage the Hy4.1 three-card trial (HY01) ([#4167](https://github.com/audiagentic/bigcherry/issues/4167)) ([497a6c2](https://github.com/audiagentic/bigcherry/commit/497a6c24889a9001aaacfba900178f19ad55f521))

## [2140.7.1](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2140.7.0...bc-radiance-2140.7.1) (2026-12-30)


### Fixes

* **radiance:** restore a killed server's power settings at the next start ([#4162](https://github.com/audiagentic/bigcherry/issues/4162)) ([432daaa](https://github.com/audiagentic/bigcherry/commit/432daaa0df2d2dbc7e35f85d070170a21719721a))

## [2140.7.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2140.6.0...bc-radiance-2140.7.0) (2026-12-30)


### New and changed

* **radiance:** run production Qwen4 on three cards as qwen4-tp3-iq8r (RSC69) ([#4151](https://github.com/audiagentic/bigcherry/issues/4151)) ([a766f0d](https://github.com/audiagentic/bigcherry/commit/a766f0d46108ec9da9ca279c144c2c553e59b192))

## [2140.6.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2140.5.0...bc-radiance-2140.6.0) (2026-12-30)


### New and changed

* **radiance:** retain up to 144 conversation snapshots on the 27B (RSC44) ([b7294ef](https://github.com/audiagentic/bigcherry/commit/b7294ef878b7dbbf9e1d685093ee90719167e3f6))

## [2140.5.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2140.4.0...bc-radiance-2140.5.0) (2026-12-30)


### New and changed

* **serving:** show planned and held expert placement ([#4134](https://github.com/audiagentic/bigcherry/issues/4134)) ([d87117a](https://github.com/audiagentic/bigcherry/commit/d87117a960cf4a87887d255fa97f6b478c49011c))

## [2140.4.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2140.3.0...bc-radiance-2140.4.0) (2026-12-30)


### New and changed

* **serving:** report layout measurement and combined helper read rates (RSC71) ([#4122](https://github.com/audiagentic/bigcherry/issues/4122)) ([3920507](https://github.com/audiagentic/bigcherry/commit/3920507e81b2c2720ffa5a78d95dbaa799fe249a))

## [2140.3.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2140.2.1...bc-radiance-2140.3.0) (2026-12-30)


### New and changed

* **radiance:** replay KV cache traces offline ([#4120](https://github.com/audiagentic/bigcherry/issues/4120)) ([3efe669](https://github.com/audiagentic/bigcherry/commit/3efe669e303a659fa0fbdc8d68dd08533b8dbd46))

## [2140.2.1](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2140.2.0...bc-radiance-2140.2.1) (2026-12-30)


### Fixes

* **radiance:** size the shared cache against each rank’s resident experts (RSC69) ([#4117](https://github.com/audiagentic/bigcherry/issues/4117)) ([4122543](https://github.com/audiagentic/bigcherry/commit/41225433e94b4b8cffbec13f1cf264547d835cbf))

## [2140.2.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2140.1.0...bc-radiance-2140.2.0) (2026-12-29)


### New and changed

* **radiance:** use overlap by default and verify RAM restores in Gate E (RSC44) ([#4094](https://github.com/audiagentic/bigcherry/issues/4094)) ([604ca54](https://github.com/audiagentic/bigcherry/commit/604ca540a34961e6d4b958c97cda4fa9f06eb92d))


### Fixes

* **radiance:** give Glimmer's windowed attention row its wave slot back (RUM82) ([#4109](https://github.com/audiagentic/bigcherry/issues/4109)) ([8744404](https://github.com/audiagentic/bigcherry/commit/8744404406be54293df3f4797acc4174f6ddf528))
* **serving:** fund mover spares for stated-cache helpers ([#4115](https://github.com/audiagentic/bigcherry/issues/4115)) ([6f0725f](https://github.com/audiagentic/bigcherry/commit/6f0725ffa37caf718fa04ab01da44665d7d8db47))

## [2140.1.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2140.0.0...bc-radiance-2140.1.0) (2026-12-29)


### New and changed

* **patch:** promote rad0150_rum79_exchange_park ([#4083](https://github.com/audiagentic/bigcherry/issues/4083)) ([8e0ae4c](https://github.com/audiagentic/bigcherry/commit/8e0ae4cb4dc3a4fc02ec1ddba6da11627d8b9903))
* **release:** the public forks show each release's own pages and About text (RUM81) ([#4073](https://github.com/audiagentic/bigcherry/issues/4073)) ([66bdd17](https://github.com/audiagentic/bigcherry/commit/66bdd17b43f7d3c729ec16bd73e548aab7b7bca1))


### Fixes

* **radiance:** rescore drafts on unequal vocabulary shards ([#4103](https://github.com/audiagentic/bigcherry/issues/4103)) ([5337fa9](https://github.com/audiagentic/bigcherry/commit/5337fa9d9ee71aba934b735ffb7db07f3c6b3561))
* **serving:** reserve experts the engine must keep ([#4104](https://github.com/audiagentic/bigcherry/issues/4104)) ([260ec23](https://github.com/audiagentic/bigcherry/commit/260ec238435eef1a456e3bb9ec1ddda067774438))

## [2140.0.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2130.10.0...bc-radiance-2140.0.0) (2026-12-29)


### New and changed

* **radiance:** move the engine pin to 2.14.0 (RUM79 part B) ([#4061](https://github.com/audiagentic/bigcherry/issues/4061)) ([8289496](https://github.com/audiagentic/bigcherry/commit/828949657c6cbb00e80a836a8b250aa1bd3822ca))

## [2130.10.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2130.9.0...bc-radiance-2130.10.0) (2026-12-29)


### New and changed

* **layouts:** faster drafting in the production Flash-Next and Glimmer layouts ([#4033](https://github.com/audiagentic/bigcherry/issues/4033)) ([1a4f813](https://github.com/audiagentic/bigcherry/commit/1a4f813598332e7740dea40d74f018b4d991a263))
* **layouts:** two helper hand-off lanes for Flash-Next ([#4024](https://github.com/audiagentic/bigcherry/issues/4024)) ([9ff0678](https://github.com/audiagentic/bigcherry/commit/9ff0678adeaa1156819ba488d0f476204a2c43d1))
* **radiance:** small-lanes auto gives a helper its second lane (RSC56) ([#4028](https://github.com/audiagentic/bigcherry/issues/4028)) ([995e29e](https://github.com/audiagentic/bigcherry/commit/995e29e66568e63e9a427bb8bb5d52584e5a1dfe))
* **release:** publish the Radiance fork to the new host, mirrored to GitHub (RUM78) ([#4052](https://github.com/audiagentic/bigcherry/issues/4052)) ([a1a86ce](https://github.com/audiagentic/bigcherry/commit/a1a86ceefd09afae2626fd08f1dd48978859edad))
* **serving:** --dispatch-stamps records a serving engine's dispatch times (ENG23) ([#4029](https://github.com/audiagentic/bigcherry/issues/4029)) ([81488b7](https://github.com/audiagentic/bigcherry/commit/81488b7e505eeb4d24b45b29a9c0cb46b2485a44))
* **serving:** keep what fits of the RAM cache at stop, in one write (RSC44 step 8) ([#4045](https://github.com/audiagentic/bigcherry/issues/4045)) ([6529353](https://github.com/audiagentic/bigcherry/commit/65293535079c0788ca855811fe163fa34e33775e))


### Fixes

* **radiance:** count a helper's pre-queue tables in its memory plan (RSC56) ([#4023](https://github.com/audiagentic/bigcherry/issues/4023)) ([c9224fc](https://github.com/audiagentic/bigcherry/commit/c9224fc7d6cfe68831b18e307202f35becb4fe9d))
* **radiance:** derive helper budgets with the stated lanes again (RSC56) ([#4030](https://github.com/audiagentic/bigcherry/issues/4030)) ([ddab31e](https://github.com/audiagentic/bigcherry/commit/ddab31e057a44301beb840e21a1222a99a2abcbc))
* **serving:** release the hook lock before histogram writes and replay plain helper plans ([#4035](https://github.com/audiagentic/bigcherry/issues/4035)) ([c905189](https://github.com/audiagentic/bigcherry/commit/c905189e7b32704af511acea83620e07f848e395))
* **serving:** start a power profile on a card without a voltage offset range ([#4031](https://github.com/audiagentic/bigcherry/issues/4031)) ([de5ea0f](https://github.com/audiagentic/bigcherry/commit/de5ea0f409c39eb4a1fa889b6bd81eb50a770306))
* **serving:** verify and start lock a release root they cannot write (RUM72) ([#4017](https://github.com/audiagentic/bigcherry/issues/4017)) ([2b80d51](https://github.com/audiagentic/bigcherry/commit/2b80d5175df9768fc2756bab104f61d2c732a832))

## [2130.9.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2130.8.0...bc-radiance-2130.9.0) (2026-12-28)


### New and changed

* **radiance:** move routed experts to ranks with spare VRAM ([#3998](https://github.com/audiagentic/bigcherry/issues/3998)) ([318b7a4](https://github.com/audiagentic/bigcherry/commit/318b7a44c57987bd0048df79fc922f09f15ca5af))
* **serving:** choose the size of the RAM cache overlap (RSC44) ([#3987](https://github.com/audiagentic/bigcherry/issues/3987)) ([dc19e37](https://github.com/audiagentic/bigcherry/commit/dc19e37c3bc3448198dee5fa99c7a04da14623a4))
* **serving:** keep recent conversations, copy ahead of prompts, and save the RAM cache before a stop (RSC44) ([#3999](https://github.com/audiagentic/bigcherry/issues/3999)) ([68e35d8](https://github.com/audiagentic/bigcherry/commit/68e35d8427103e2da6740fdb32612d22bb23d8ac))


### Fixes

* **radiance:** a request a helper brought down names the helper (RUM31) ([#4009](https://github.com/audiagentic/bigcherry/issues/4009)) ([bf4316f](https://github.com/audiagentic/bigcherry/commit/bf4316f55c223484bb5ce7a6e64ffa84aec0b470))
* **radiance:** share rank zero's picks before advancing multi-card sequences ([#4011](https://github.com/audiagentic/bigcherry/issues/4011)) ([6f8cea1](https://github.com/audiagentic/bigcherry/commit/6f8cea1101569f8f7d81943ccea283ed2ab80212))

## [2130.8.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2130.7.0...bc-radiance-2130.8.0) (2026-12-28)


### New and changed

* **radiance:** run Glimmer's R9700 windowed decode on the matrix cores with 16/8 (RUM71) ([#3980](https://github.com/audiagentic/bigcherry/issues/3980)) ([d23de94](https://github.com/audiagentic/bigcherry/commit/d23de94275e0ecbc6aa27d0c893286f62f3f08d7))
* **release:** publish the Radiance fork from CI, mark it as BigCherry's build, build all GPU targets (RUM70) ([#3962](https://github.com/audiagentic/bigcherry/issues/3962)) ([60816c9](https://github.com/audiagentic/bigcherry/commit/60816c9949e65bf3fe25b528e19275f3f33d8c83))
* **serving:** keep each model's conversations over a swap, in RAM or on disk (RSC38) ([#3978](https://github.com/audiagentic/bigcherry/issues/3978)) ([b61197d](https://github.com/audiagentic/bigcherry/commit/b61197d8a525fd89274b39b9854f716eff1aa54c))
* **serving:** no host pool when every rank holds its experts (NCK27) ([#3963](https://github.com/audiagentic/bigcherry/issues/3963)) ([34cb616](https://github.com/audiagentic/bigcherry/commit/34cb61645eb543cb7b74adff8c72a8345263f66c))


### Fixes

* **radiance:** records-migrate converts the older stored manifests it refused ([#3970](https://github.com/audiagentic/bigcherry/issues/3970)) ([a002759](https://github.com/audiagentic/bigcherry/commit/a002759e6faad040153835b41d278748684884ea))
* **serving:** save a disk kept cache before the stop, so a large one is not cut off (RSC66) ([#3983](https://github.com/audiagentic/bigcherry/issues/3983)) ([884b698](https://github.com/audiagentic/bigcherry/commit/884b698b199aa8fa8afe18f6fce4726931f0b089))


### Performance

* **radiance:** use native XTX prefill for packed GQA6 attention ([#3965](https://github.com/audiagentic/bigcherry/issues/3965)) ([8170fe6](https://github.com/audiagentic/bigcherry/commit/8170fe66ca603a99bb433b73ad6fe57ed19e2674))

## [2130.7.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2130.6.0...bc-radiance-2130.7.0) (2026-12-28)


### New and changed

* **patch:** promote rad0142_draft_window_default ([#3926](https://github.com/audiagentic/bigcherry/issues/3926)) ([2b4d806](https://github.com/audiagentic/bigcherry/commit/2b4d8061205959736f6d77bc818699845dd35ef6))
* **patch:** serve a shorter length where one session does not fit (RSC55 5c) ([#3942](https://github.com/audiagentic/bigcherry/issues/3942)) ([998758e](https://github.com/audiagentic/bigcherry/commit/998758eb4d3bfced99f451f65705b598e42cbea7))
* **patch:** use what fits for a cache or length that does not (RSC55 5b) ([#3936](https://github.com/audiagentic/bigcherry/issues/3936)) ([77fb1da](https://github.com/audiagentic/bigcherry/commit/77fb1dab6a7e18e20092dede2565e7e1c76de3b0))
* **radiance:** bc-serve composes the kernel list from archs.yaml when a config states none (KSR05) ([#3958](https://github.com/audiagentic/bigcherry/issues/3958)) ([75cab01](https://github.com/audiagentic/bigcherry/commit/75cab0100237996b6962c0cb4caa2997fb8804c6))
* **radiance:** the start log names each stage's read rate (RSC63 step 3) ([#3940](https://github.com/audiagentic/bigcherry/issues/3940)) ([9b102e0](https://github.com/audiagentic/bigcherry/commit/9b102e0fc02efb26a4910413218cdf733f43305b))
* **serving:** serve several layouts on one port, switched by the request's model name (RSC38) ([#3960](https://github.com/audiagentic/bigcherry/issues/3960)) ([599c370](https://github.com/audiagentic/bigcherry/commit/599c370b1e92fac450d409fe87ef21d997318ae7))
* **serving:** start again once when free memory shrank (RSC55 5a) ([#3935](https://github.com/audiagentic/bigcherry/issues/3935)) ([2900aac](https://github.com/audiagentic/bigcherry/commit/2900aaca4e93ef1bd41f60ad63587b3b00735226))


### Performance

* **radiance:** use native XTX decode for packed GQA6 attention ([#3961](https://github.com/audiagentic/bigcherry/issues/3961)) ([b6c9df6](https://github.com/audiagentic/bigcherry/commit/b6c9df6c5731c13fef9cb4473e4f1e6c893063d7))

## [2130.6.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2130.5.0...bc-radiance-2130.6.0) (2026-12-27)


### New and changed

* **layouts:** select three-card Glimmer with 16/8 cache ([#3914](https://github.com/audiagentic/bigcherry/issues/3914)) ([019a50c](https://github.com/audiagentic/bigcherry/commit/019a50c6a24e2348f3206d94db93e36e8779b64f))
* **radiance:** expand shared NemoChonk cache with 16/8 and resident experts ([#3908](https://github.com/audiagentic/bigcherry/issues/3908)) ([7ef71df](https://github.com/audiagentic/bigcherry/commit/7ef71df80331bff532b69274fb841ec8db64c7e1))
* **radiance:** experts first on unequal ranks, and kv-cache-priority (NCK27 part A) ([#3915](https://github.com/audiagentic/bigcherry/issues/3915)) ([c44e88b](https://github.com/audiagentic/bigcherry/commit/c44e88b20311e681e9b1ba6cd5c74f5f4ac1dea8))
* **radiance:** releases carry no layouts; bc-serve reads them from the host's folder (RSC52) ([#3913](https://github.com/audiagentic/bigcherry/issues/3913)) ([b4e6d74](https://github.com/audiagentic/bigcherry/commit/b4e6d74964ad78acb36ea19f9c6b3578786edb96))


### Fixes

* **radiance:** one mailbox library per engine card (KSR08 PR 3) ([#3906](https://github.com/audiagentic/bigcherry/issues/3906)) ([8386fb6](https://github.com/audiagentic/bigcherry/commit/8386fb6250437d217417ecfbeee59c8308486092))


### Performance

* **radiance:** opt-in coded host exchange for three-rank serial reductions (GLM15) ([#3912](https://github.com/audiagentic/bigcherry/issues/3912)) ([6a37db4](https://github.com/audiagentic/bigcherry/commit/6a37db407b3cecbfe01893a60de05730836e9d07))

## [2130.5.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2130.4.0...bc-radiance-2130.5.0) (2026-12-27)


### New and changed

* **patch:** promote rad0146_rsc63_table_direct ([#3904](https://github.com/audiagentic/bigcherry/issues/3904)) ([f4810aa](https://github.com/audiagentic/bigcherry/commit/f4810aaa89c66e4c145498a94c62723f9e8c7a8f))
* **radiance:** packed Glimmer test layout for XTX, XTX and R9700 (GLM15 C) ([#3886](https://github.com/audiagentic/bigcherry/issues/3886)) ([dca238f](https://github.com/audiagentic/bigcherry/commit/dca238ffceab19307b76a394c8ae7b4ef6d6faee))
* **radiance:** three-rank exchange pieces below the size threshold, with a lower limit (GLM15) ([#3887](https://github.com/audiagentic/bigcherry/issues/3887)) ([cd392b7](https://github.com/audiagentic/bigcherry/commit/cd392b7cb28126cc3b223dfe64715271b02fba0c))


### Performance

* **radiance:** copy the n-gram table with direct reads (RSC63) ([#3890](https://github.com/audiagentic/bigcherry/issues/3890)) ([cb862df](https://github.com/audiagentic/bigcherry/commit/cb862df12fa3d533b7a92355f4569c807bae63f3))
* **radiance:** read the helper's experts ahead with direct reads (RSC63) ([#3891](https://github.com/audiagentic/bigcherry/issues/3891)) ([230c170](https://github.com/audiagentic/bigcherry/commit/230c170328f25bcc136d424f7d9c43ed3f6e2d2d))
* **radiance:** two exchange pieces for the three-card 27B at four and eight clients (GLM15) ([#3894](https://github.com/audiagentic/bigcherry/issues/3894)) ([ba7fd2e](https://github.com/audiagentic/bigcherry/commit/ba7fd2eb2b6a72471d32b830c638e0b16cc98726))

## [2130.4.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2130.3.0...bc-radiance-2130.4.0) (2026-12-26)


### New and changed

* **patch:** promote rad0144_rsc53_experts_first ([#3865](https://github.com/audiagentic/bigcherry/issues/3865)) ([7f949e7](https://github.com/audiagentic/bigcherry/commit/7f949e7424796eeaf4984efdfde80515c351c28b))
* **radiance:** fused norm, rotary and 16/8 cache write at head 128 (GLM15) ([#3870](https://github.com/audiagentic/bigcherry/issues/3870)) ([ec47ec6](https://github.com/audiagentic/bigcherry/commit/ec47ec6b61a54d9ee32d545657714d8c47f80314))
* **radiance:** native XTX packed attention for two-card Glimmer (GLM15 B) ([#3862](https://github.com/audiagentic/bigcherry/issues/3862)) ([7b5d747](https://github.com/audiagentic/bigcherry/commit/7b5d747f3c8fd79c275392c3f03408d704de15b5))


### Fixes

* **radiance:** hold small_rows to max_rows only without a small-lane ladder ([#3880](https://github.com/audiagentic/bigcherry/issues/3880)) ([49c5353](https://github.com/audiagentic/bigcherry/commit/49c5353084ad77281aaf714c8bdc7113cb140ac0))


### Performance

* **radiance:** pair sorted MXFP4 down projection rows on XTX (NCK26) ([#3879](https://github.com/audiagentic/bigcherry/issues/3879)) ([34dbf6c](https://github.com/audiagentic/bigcherry/commit/34dbf6cdf76641d82f6f17bf909aab1ee1fa7987))

## [2130.3.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2130.2.0...bc-radiance-2130.3.0) (2026-12-26)


### New and changed

* **patch:** promote rad0143_rsc61_kv_on_step ([#3860](https://github.com/audiagentic/bigcherry/issues/3860)) ([72d0426](https://github.com/audiagentic/bigcherry/commit/72d04262f0df4809408aac2e8ba5a94dfacc8f95))

## [2130.2.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2130.1.0...bc-radiance-2130.2.0) (2026-12-26)


### New and changed

* **patch:** promote rad0140_rsc61_xp_idle ([#3839](https://github.com/audiagentic/bigcherry/issues/3839)) ([59152c0](https://github.com/audiagentic/bigcherry/commit/59152c080d09eba478e61f18038af4eba7b53a34))
* **radiance:** an unstated RAM cache is at least 1.5 times the card cache (RSC59) ([#3800](https://github.com/audiagentic/bigcherry/issues/3800)) ([946c9b4](https://github.com/audiagentic/bigcherry/commit/946c9b420f972a78e8aaf9b482edbccb2102c216))
* **radiance:** packed 16/8 cache rows for Qwen4 on two XTX ship in libr3d-bc (RSC46) ([#3821](https://github.com/audiagentic/bigcherry/issues/3821)) ([a37e21b](https://github.com/audiagentic/bigcherry/commit/a37e21b64dc80ca140136fa1d1d7ef5b6d7d96ba))
* **radiance:** state the helper's small lanes with x-bigcherry.handoff.small-lanes (RSC56) ([#3842](https://github.com/audiagentic/bigcherry/issues/3842)) ([c6cd16b](https://github.com/audiagentic/bigcherry/commit/c6cd16bb217e89cc7cd3732be170056582dec4cf))
* **radiance:** the helper worker's lane in use queues ahead and releases its slots (RSC56) ([#3832](https://github.com/audiagentic/bigcherry/issues/3832)) ([f6dc835](https://github.com/audiagentic/bigcherry/commit/f6dc835e8d2b419c5ed3477c67dbc0073b096949))
* **serving:** fewer measuring rounds on a fresh start (RSC51) ([#3804](https://github.com/audiagentic/bigcherry/issues/3804)) ([9010a8f](https://github.com/audiagentic/bigcherry/commit/9010a8f8de97b113069b7d1cee5d40d3909d74ea))
* **serving:** turn the RAM cache on for three layouts ([#3771](https://github.com/audiagentic/bigcherry/issues/3771)) ([e1fa557](https://github.com/audiagentic/bigcherry/commit/e1fa55798fcd7385bb5faec8f89dd0467fafd9ed))


### Fixes

* **radiance:** reload a stalled lane queue on a helper without MES (RSC57) ([#3767](https://github.com/audiagentic/bigcherry/issues/3767)) ([c093013](https://github.com/audiagentic/bigcherry/commit/c0930135d409174387562dfa6ac489ba76e8b773))
* **radiance:** take a helper's stall looks in order (RSC57) ([#3807](https://github.com/audiagentic/bigcherry/issues/3807)) ([990332e](https://github.com/audiagentic/bigcherry/commit/990332e1c844cc78ebc4055940e0406a3e23fe25))


### Performance

* **radiance:** serve Qwen4's E4M3 gated-residual read from libr3d's unit (RSC46) ([#3835](https://github.com/audiagentic/bigcherry/issues/3835)) ([6f59d9f](https://github.com/audiagentic/bigcherry/commit/6f59d9f55d867bc78dbc775c739b1a6def67f98b))
* **radiance:** serve Qwen4's int8 prefill and gated decode from upstream's rows (RSC46) ([#3828](https://github.com/audiagentic/bigcherry/issues/3828)) ([5ff8193](https://github.com/audiagentic/bigcherry/commit/5ff819390a92b38234e8f10e322acc2692d0e992))

## [2130.1.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2130.0.0...bc-radiance-2130.1.0) (2026-12-25)


### New and changed

* **patch:** promote rad0136_prefill_loan_return ([#3768](https://github.com/audiagentic/bigcherry/issues/3768)) ([247fbe5](https://github.com/audiagentic/bigcherry/commit/247fbe581f5d830c0f475e7e3f64c1ed6941a77e))
* **radiance:** report actual rank memory and classify expert spill ([#3737](https://github.com/audiagentic/bigcherry/issues/3737)) ([4f65e26](https://github.com/audiagentic/bigcherry/commit/4f65e265385560a4954e68b98d018b10306e8151))


### Fixes

* **ci:** fetch Radiance source from the reachable mirror ([#3744](https://github.com/audiagentic/bigcherry/issues/3744)) ([8a1c31d](https://github.com/audiagentic/bigcherry/commit/8a1c31d7fd0e0bd99241679e0b08e5721bf507ed))
* **radiance:** avoid repeated walks of unprotected cache tails ([#3766](https://github.com/audiagentic/bigcherry/issues/3766)) ([d707c64](https://github.com/audiagentic/bigcherry/commit/d707c640d2e87027825ba4e3ed25e442624a5667))
* **radiance:** link imported cache entries into the prefix tree ([#3719](https://github.com/audiagentic/bigcherry/issues/3719)) ([4d2d33b](https://github.com/audiagentic/bigcherry/commit/4d2d33b130b36f75953773d0eda7a6b48316639d))
* **serving:** include pipelined prefill in startup history ([#3736](https://github.com/audiagentic/bigcherry/issues/3736)) ([272105e](https://github.com/audiagentic/bigcherry/commit/272105e7422485e0d2644c0ea02817f722dcf1c1))

## [2130.0.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2121.4.0...bc-radiance-2130.0.0) (2026-12-24)


### New and changed

* **radiance:** bump Radiance 2.12.1 to v2.13.0 (ABI 53) ([#3731](https://github.com/audiagentic/bigcherry/issues/3731)) ([f358431](https://github.com/audiagentic/bigcherry/commit/f358431d910aba199d69028cd294845dca2cbc43))
* **serving:** explain helper, drafter and RAM cache readiness at startup ([#3723](https://github.com/audiagentic/bigcherry/issues/3723)) ([25d559f](https://github.com/audiagentic/bigcherry/commit/25d559f2f224d51cfa4aec2f04df5298b2dce86d))
* **serving:** explain when fused writes prevent requested prefill overlap ([#3728](https://github.com/audiagentic/bigcherry/issues/3728)) ([6809ad6](https://github.com/audiagentic/bigcherry/commit/6809ad60a86f29f8b66958b1dfbd4c1306a25e44))
* **serving:** show changes since the last successful start ([#3724](https://github.com/audiagentic/bigcherry/issues/3724)) ([91f36e3](https://github.com/audiagentic/bigcherry/commit/91f36e3f90e9bfd9272c7a6bf303344fd0b60a6f))

## [2121.4.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2121.3.0...bc-radiance-2121.4.0) (2026-12-24)


### New and changed

* **radiance:** let the RDNA2 helper hold IQR experts through upstream's row ([#3683](https://github.com/audiagentic/bigcherry/issues/3683)) ([0187c42](https://github.com/audiagentic/bigcherry/commit/0187c42557cdd08f0ea53ae4a24b163859b261af))
* **radiance:** prepare a test home for an experimental kernel library and check which row it uses (KSR11) ([#3679](https://github.com/audiagentic/bigcherry/issues/3679)) ([0f61b58](https://github.com/audiagentic/bigcherry/commit/0f61b58469241d058f6fcdfc60c91ee9e0f41203))
* **radiance:** serve NemoChonk with the host KV tier and a snapshot store sized with it ([#3680](https://github.com/audiagentic/bigcherry/issues/3680)) ([64ba7ef](https://github.com/audiagentic/bigcherry/commit/64ba7efa842e549e8ab6fbb8880130891f86c476))
* **radiance:** serve the model's maximum or the whole cache on every shipped layout, 8 sessions ([#3632](https://github.com/audiagentic/bigcherry/issues/3632)) ([0401edd](https://github.com/audiagentic/bigcherry/commit/0401eddc9f61931d93bc8fae97c8755065b26940))
* **radiance:** show effective settings at startup and in status ([#3716](https://github.com/audiagentic/bigcherry/issues/3716)) ([4b7807a](https://github.com/audiagentic/bigcherry/commit/4b7807a3d572acd210957a522176f428c23810be))


### Fixes

* **radiance:** a never-issued weight table no longer refuses a helper's prequeue (RSC54) ([#3711](https://github.com/audiagentic/bigcherry/issues/3711)) ([a98920b](https://github.com/audiagentic/bigcherry/commit/a98920b5e1f7eccdd3c88e38018316dcf23f9a85))
* **radiance:** IQR helpers prequeue, and a refused prequeue no longer stops the start (RSC54) ([#3704](https://github.com/audiagentic/bigcherry/issues/3704)) ([0609ce9](https://github.com/audiagentic/bigcherry/commit/0609ce9a868dc7eb8c386bbb36d0624cf9587722))
* **radiance:** keep NemoChonk experts resident with eight sessions ([#3710](https://github.com/audiagentic/bigcherry/issues/3710)) ([bcedc04](https://github.com/audiagentic/bigcherry/commit/bcedc046023425875e50b80c3920ab61b7f9736f))
* **serving:** require expert counts and remove fixed helper costs ([#3702](https://github.com/audiagentic/bigcherry/issues/3702)) ([15273f1](https://github.com/audiagentic/bigcherry/commit/15273f14c8f45e6a1db83a15a5dfed3125fa59f4))


### Performance

* **radiance:** tune the NemoChonk three-card exchange for long prompts ([#3706](https://github.com/audiagentic/bigcherry/issues/3706)) ([642ea66](https://github.com/audiagentic/bigcherry/commit/642ea665d89e229f265fb4422f14519614e1cd66))

## [2121.3.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2121.2.0...bc-radiance-2121.3.0) (2026-12-24)


### New and changed

* **radiance:** generate a local release branch and annotated tag (RUM70) ([#3637](https://github.com/audiagentic/bigcherry/issues/3637)) ([2bb186d](https://github.com/audiagentic/bigcherry/commit/2bb186d465a94f12c307119931a11dec6a182161))


### Fixes

* **radiance:** keep layouts and heat data out of fork source tags ([#3659](https://github.com/audiagentic/bigcherry/issues/3659)) ([ac5be13](https://github.com/audiagentic/bigcherry/commit/ac5be13c3c86f40fb69574793aff7dbbacce396f))
* **radiance:** prune unused dense IQR kernels on gfx1100 and gfx1201 ([#3673](https://github.com/audiagentic/bigcherry/issues/3673)) ([80affde](https://github.com/audiagentic/bigcherry/commit/80affdeb9eebafc4782371f0ceee99d248f4141c))
* **radiance:** wait for helper layer maps to the startup deadline, not 30 seconds ([#3676](https://github.com/audiagentic/bigcherry/issues/3676)) ([8708ab4](https://github.com/audiagentic/bigcherry/commit/8708ab436d1bed574967863eef2ef32868aa90ab))


### Performance

* **radiance:** reuse short expert inputs across eight XTX outputs ([#3645](https://github.com/audiagentic/bigcherry/issues/3645)) ([c56ccf3](https://github.com/audiagentic/bigcherry/commit/c56ccf3e732aa3d17dcbb469119e439dc5a1eabf))

## [2121.2.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2121.1.1...bc-radiance-2121.2.0) (2026-12-23)


### New and changed

* **radiance:** size the snapshot store with the cache it serves (checkpoint_share resumable) ([#3625](https://github.com/audiagentic/bigcherry/issues/3625)) ([5d064ea](https://github.com/audiagentic/bigcherry/commit/5d064eaecb5af8ad372f0a33205b7f1ba8e3b206))

## [2121.1.1](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2121.1.0...bc-radiance-2121.1.1) (2026-12-23)


### Performance

* **radiance:** accelerate wide MXFP4 expert prefill on gfx1100 ([#3620](https://github.com/audiagentic/bigcherry/issues/3620)) ([9dca527](https://github.com/audiagentic/bigcherry/commit/9dca527ff1dac856f93659af84ddbba36d104b1d))

## [2121.1.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2121.0.2...bc-radiance-2121.1.0) (2026-12-23)


### New and changed

* **radiance:** experiment checkpoint-cost-order, evict the snapshot that is cheapest to recompute ([#3610](https://github.com/audiagentic/bigcherry/issues/3610)) ([48be615](https://github.com/audiagentic/bigcherry/commit/48be615c7337bb3a2cc2ab48bb13e2ddb5209bb0))

## [2121.0.2](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2121.0.1...bc-radiance-2121.0.2) (2026-12-23)


### Fixes

* **radiance:** fail a composition on a skipped patch edit, and apply the rad0082 copy counter (RCS31) ([#3615](https://github.com/audiagentic/bigcherry/issues/3615)) ([5199022](https://github.com/audiagentic/bigcherry/commit/5199022db891ebe04db91af046bb8158efa27d82))
* **radiance:** reserve usable payload for single-rank Nano helper placement ([#3613](https://github.com/audiagentic/bigcherry/issues/3613)) ([b40ee34](https://github.com/audiagentic/bigcherry/commit/b40ee344c9e4819f760362f2fc9adf38a8d7bccc))

## [2121.0.1](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2121.0.0...bc-radiance-2121.0.1) (2026-12-23)


### Fixes

* **radiance:** admit MXFP4 helpers and fit Nano expert spares across ranks ([#3608](https://github.com/audiagentic/bigcherry/issues/3608)) ([ca1385b](https://github.com/audiagentic/bigcherry/commit/ca1385bf438fcdcdf2baa684d4c06ba0bfa12c1e))

## [2121.0.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2120.10.0...bc-radiance-2121.0.0) (2026-12-23)


### New and changed

* **radiance:** bump Radiance to 2.12.1 ([#3601](https://github.com/audiagentic/bigcherry/issues/3601)) ([0a468e2](https://github.com/audiagentic/bigcherry/commit/0a468e2644b84a8e9670f58f3d39776ad1bf6f79))

## [2120.10.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2120.9.1...bc-radiance-2120.10.0) (2026-12-23)


### New and changed

* **radiance:** let one session use the model's maximum context on the shipped configs ([#3563](https://github.com/audiagentic/bigcherry/issues/3563)) ([ef6992e](https://github.com/audiagentic/bigcherry/commit/ef6992e81bcf3ac19d42dc793f78f32d7df2fd43))

## [2120.9.1](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2120.9.0...bc-radiance-2120.9.1) (2026-12-23)


### Fixes

* **radiance:** limit the derived expert pool to available host memory ([#3581](https://github.com/audiagentic/bigcherry/issues/3581)) ([c2df8da](https://github.com/audiagentic/bigcherry/commit/c2df8da61c3809a462cf278183e3dc92f766206b))

## [2120.9.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2120.8.3...bc-radiance-2120.9.0) (2026-12-23)


### New and changed

* **radiance:** add packed GQA8 cache support for Qwen4 on the R9700 ([#3583](https://github.com/audiagentic/bigcherry/issues/3583)) ([dce0f20](https://github.com/audiagentic/bigcherry/commit/dce0f2024e05b49c1bfabdb12688c84c21e24202))

## [2120.8.3](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2120.8.2...bc-radiance-2120.8.3) (2026-12-23)


### Fixes

* **radiance:** the host side of the remote-MoE hand-off is its own library (KSR08) ([#3555](https://github.com/audiagentic/bigcherry/issues/3555)) ([2592cf8](https://github.com/audiagentic/bigcherry/commit/2592cf81d059c087517a3bf6ae510341695be024))

## [2120.8.2](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2120.8.1...bc-radiance-2120.8.2) (2026-12-23)


### Fixes

* **serving:** let tiered starts measure beyond the initial host pool ([#3559](https://github.com/audiagentic/bigcherry/issues/3559)) ([f4e8449](https://github.com/audiagentic/bigcherry/commit/f4e8449e790f7e382f9b94ad4443ac350738ac7c))

## [2120.8.1](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2120.8.0...bc-radiance-2120.8.1) (2026-12-23)


### Performance

* **libr3d-bc:** leave bf16 GEMM with up to 8 rows to libr3d's faster kernel ([#3554](https://github.com/audiagentic/bigcherry/issues/3554)) ([5116f82](https://github.com/audiagentic/bigcherry/commit/5116f823ad9d46993ca53eb09ae06de3808e3207))

## [2120.8.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2120.7.0...bc-radiance-2120.8.0) (2026-12-23)


### New and changed

* **tooling:** collect Radiance kernel needs and audit saved traces ([#3561](https://github.com/audiagentic/bigcherry/issues/3561)) ([97e501f](https://github.com/audiagentic/bigcherry/commit/97e501fe163bb889b97ccab74071bdcf7cd220a2))

## [2120.7.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2120.6.4...bc-radiance-2120.7.0) (2026-12-23)


### New and changed

* **radiance:** stop device starts on per-band CPU fallback ([#3545](https://github.com/audiagentic/bigcherry/issues/3545)) ([af03c82](https://github.com/audiagentic/bigcherry/commit/af03c82d2df43378025e448a61292cc22245f157))

## [2120.6.4](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2120.6.3...bc-radiance-2120.6.4) (2026-12-23)


### Fixes

* **radiance:** a full host saves the most recent conversations at a stop (RSC38) ([#3530](https://github.com/audiagentic/bigcherry/issues/3530)) ([29c134b](https://github.com/audiagentic/bigcherry/commit/29c134bfa1e4cef530334a19384e0cf9a680b5dc))

## [2120.6.3](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2120.6.2...bc-radiance-2120.6.3) (2026-12-23)


### Performance

* **radiance:** run gated E4M3 quantisation natively on RX 6900 XT ([#3531](https://github.com/audiagentic/bigcherry/issues/3531)) ([6a34789](https://github.com/audiagentic/bigcherry/commit/6a347891873ae29cd4c6b77a12662a17bb2ad016))

## [2120.6.2](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2120.6.1...bc-radiance-2120.6.2) (2026-12-23)


### Fixes

* **radiance:** faster, more accurate int8 attention at head 128 on 7900 XTX ([#3523](https://github.com/audiagentic/bigcherry/issues/3523)) ([ffd719b](https://github.com/audiagentic/bigcherry/commit/ffd719bf6212664b5ec47251e56c09b9c4571044))

## [2120.6.1](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2120.6.0...bc-radiance-2120.6.1) (2026-12-23)


### Fixes

* **radiance:** record the gqa12 unit as not built on gfx11 and check composition in CI ([#3513](https://github.com/audiagentic/bigcherry/issues/3513)) ([1bbff98](https://github.com/audiagentic/bigcherry/commit/1bbff988df5f40cab7c1e572642aeebb42b2e29c))

## [2120.6.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2120.5.0...bc-radiance-2120.6.0) (2026-12-22)


### New and changed

* **patch:** promote rad0130_context_defaults ([#3509](https://github.com/audiagentic/bigcherry/issues/3509)) ([d1fb677](https://github.com/audiagentic/bigcherry/commit/d1fb677de97067c38fd80ac37ea4b892dc6b42ab))


### Fixes

* **radiance:** a conversation that does not fit the host KV tier keeps its start ([#3508](https://github.com/audiagentic/bigcherry/issues/3508)) ([670a7bb](https://github.com/audiagentic/bigcherry/commit/670a7bb3ca15a66d2eb55af380769970b89f9a15))
* **radiance:** lower the RX 6900 XT helper limits in the efficient power profile example ([#3511](https://github.com/audiagentic/bigcherry/issues/3511)) ([f0e5a9c](https://github.com/audiagentic/bigcherry/commit/f0e5a9cf06592295d58ab4c0787de5d9228f6f1d))
* **radiance:** more accurate 16/8 prefill attention at head 128 ([#3510](https://github.com/audiagentic/bigcherry/issues/3510)) ([c64f7e1](https://github.com/audiagentic/bigcherry/commit/c64f7e188b3aaae1da5a42b16c90041485db09f2))


### Performance

* **radiance:** run helper input rotation natively on gfx1030 ([#3504](https://github.com/audiagentic/bigcherry/issues/3504)) ([8ca073f](https://github.com/audiagentic/bigcherry/commit/8ca073f82dfb906509cf320a93857d3a801de730))

## [2120.5.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2120.4.1...bc-radiance-2120.5.0) (2026-12-22)


### New and changed

* **patch:** promote rad0132_tier_empty_leader ([#3502](https://github.com/audiagentic/bigcherry/issues/3502)) ([cb4c250](https://github.com/audiagentic/bigcherry/commit/cb4c2509b499261543cd779b7dd2cc80e5e3bc9e))

## [2120.4.1](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2120.4.0...bc-radiance-2120.4.1) (2026-12-22)


### Fixes

* **radiance:** one packed bf16_i8 KV patch; retire fp8 and bf16_fp8 KV on Flash-Next ([#3477](https://github.com/audiagentic/bigcherry/issues/3477)) ([8bf7b90](https://github.com/audiagentic/bigcherry/commit/8bf7b90e80d001fe7c2b1fe685915a637fe1d3a1))

## [2120.4.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2120.3.2...bc-radiance-2120.4.0) (2026-12-22)


### New and changed

* **archs:** a 7900 XTX helper accepts IQ8R experts ([#3088](https://github.com/audiagentic/bigcherry/issues/3088)) ([9331971](https://github.com/audiagentic/bigcherry/commit/9331971459f66805e1c68a55486797375e7e1d4f))
* **configs:** 819,200-token sessions on the long Qwen 27B configuration ([361daff](https://github.com/audiagentic/bigcherry/commit/361daffee89125922c66bf17fcc0a33bbb1190e3))
* libr3d-bc owned W4 Gemv row for gfx1100 ([#3052](https://github.com/audiagentic/bigcherry/issues/3052)) ([ea6a659](https://github.com/audiagentic/bigcherry/commit/ea6a659d4f998a8a511725af6274e3260f9838f5))
* libr4d-bc owned W4 Gemv row for gfx1201 ([#3049](https://github.com/audiagentic/bigcherry/issues/3049)) ([10c6a1e](https://github.com/audiagentic/bigcherry/commit/10c6a1e5ca2334c1dde66efc50488db34a9f0d57))
* **moe-remote:** the native pre-queue serves several helpers and combine ([#3092](https://github.com/audiagentic/bigcherry/issues/3092)) ([fb08ed6](https://github.com/audiagentic/bigcherry/commit/fb08ed6d092d418d89e594c611cec751c11859b9))
* **moe-remote:** W4NL64 helper lanes run the engine's expert block and pre-queue ([#3104](https://github.com/audiagentic/bigcherry/issues/3104)) ([94c094e](https://github.com/audiagentic/bigcherry/commit/94c094e5e50894c685da39c5b2393936f2b7a8ef))
* **patch:** promote rad0111_moe_route_report_opt_out ([#3169](https://github.com/audiagentic/bigcherry/issues/3169)) ([99617d0](https://github.com/audiagentic/bigcherry/commit/99617d0d3652b72f9ba8f40a55d3831c8f399363))
* **patch:** promote rad0120_glm03_kvfirst, rad0121_glm04_museglimmer_owned ([#3298](https://github.com/audiagentic/bigcherry/issues/3298)) ([7f049a6](https://github.com/audiagentic/bigcherry/commit/7f049a63fbaf75b36876bf05cb92196891891406))
* **patch:** promote rad0128_glm10_pipelined_prefill ([#3359](https://github.com/audiagentic/bigcherry/issues/3359)) ([1b3dae6](https://github.com/audiagentic/bigcherry/commit/1b3dae641415287073c98e822bc9a24f471ea57d))
* **platform:** review Radiance capabilities and verified tuning receipts offline ([#3354](https://github.com/audiagentic/bigcherry/issues/3354)) ([63e0d0a](https://github.com/audiagentic/bigcherry/commit/63e0d0a924c9cb49b8e7708fb2fede424cb2b4b6))
* **radiance:** bring up NemoChonk TP1 and probe packed MXFP4 decode ([#3310](https://github.com/audiagentic/bigcherry/issues/3310)) ([7faf2ca](https://github.com/audiagentic/bigcherry/commit/7faf2caf87e5c60897ff84e1c2670893c7575188))
* **radiance:** build the draft coupling kernels for gfx1100 ([#3347](https://github.com/audiagentic/bigcherry/issues/3347)) ([ef59a35](https://github.com/audiagentic/bigcherry/commit/ef59a3552dd6a29c70eeeed640e1fa0fb68c31a7))
* **radiance:** bump Radiance 2.9.0 to v2.11.0 (ABI 52) ([#3258](https://github.com/audiagentic/bigcherry/issues/3258)) ([ca0566f](https://github.com/audiagentic/bigcherry/commit/ca0566ffd84fd58c2d22fa30835ec531fc9fb243))
* **radiance:** bump to 2.12.0 and restore Gate E decode performance ([#3414](https://github.com/audiagentic/bigcherry/issues/3414)) ([4187716](https://github.com/audiagentic/bigcherry/commit/4187716eddac4fcd21062537eab5ee9f2a26fb10))
* **radiance:** context length defaults and configurable session time limits ([#3433](https://github.com/audiagentic/bigcherry/issues/3433)) ([2b4db62](https://github.com/audiagentic/bigcherry/commit/2b4db6249e387acdd3a73c99e2a17f9ba41358b6))
* **radiance:** exact native gfx1100 global attention for Muse Glimmer (libr3d-bc) ([#3303](https://github.com/audiagentic/bigcherry/issues/3303)) ([223e9d4](https://github.com/audiagentic/bigcherry/commit/223e9d49fe39ed07de93bc0d2e34cead7f882e13))
* **radiance:** Glimmer TP2 serves 16/8 KV; both Glimmer configs run at stock power ([#3371](https://github.com/audiagentic/bigcherry/issues/3371)) ([f2e967e](https://github.com/audiagentic/bigcherry/commit/f2e967e41a33ea223af5c7233a13e16202317337))
* **radiance:** GLM02 Glimmer 1.5 TP2 config for the two XTX ([#3280](https://github.com/audiagentic/bigcherry/issues/3280)) ([aac98d7](https://github.com/audiagentic/bigcherry/commit/aac98d72793468581e1d02fcfe27021ab7333b8a))
* **radiance:** GLM02 h128 gqa16 attention rows in libr3d-bc ([#3278](https://github.com/audiagentic/bigcherry/issues/3278)) ([2e2315b](https://github.com/audiagentic/bigcherry/commit/2e2315bee94277d637ea2b7e5355469707ac5d8b))
* **radiance:** learn expert placement from earlier sessions, off by default ([#3464](https://github.com/audiagentic/bigcherry/issues/3464)) ([5729553](https://github.com/audiagentic/bigcherry/commit/5729553ad5ec224d6cca63cdd6373aa651546f4f))
* **radiance:** load Nano TP3 with uneven vocabulary and complete XTX routing ([#3324](https://github.com/audiagentic/bigcherry/issues/3324)) ([4121304](https://github.com/audiagentic/bigcherry/commit/4121304237c0b5a4b4413dc912e72c281b5e87e4))
* **radiance:** Muse Glimmer serves a packed 16/8 KV cache at head_dim 128 ([#3327](https://github.com/audiagentic/bigcherry/issues/3327)) ([17d35e3](https://github.com/audiagentic/bigcherry/commit/17d35e3a56de287b02d5fde5ac650eff1968b6f5))
* **radiance:** Muse Glimmer's window prefill takes the exact native gfx11 form ([#3308](https://github.com/audiagentic/bigcherry/issues/3308)) ([e472b5e](https://github.com/audiagentic/bigcherry/commit/e472b5e483c525dcba68e3ec689e3249f92e1281))
* **radiance:** register h128 GQA 8 attention rows in libr3d-bc for Muse Glimmer (GLM05) ([#3270](https://github.com/audiagentic/bigcherry/issues/3270)) ([f8b51fe](https://github.com/audiagentic/bigcherry/commit/f8b51fe6943c571bf20847e28ff1e8e60b0e4ad5))
* **radiance:** serve NemoChonk Nano with resident TP3 experts and block MTP ([#3428](https://github.com/audiagentic/bigcherry/issues/3428)) ([6e3652a](https://github.com/audiagentic/bigcherry/commit/6e3652ae6e3d5273d9626b00f9465cfebe4e6861))
* **radiance:** stage native Nano MXFP4 experts on the 6900 helper ([#3326](https://github.com/audiagentic/bigcherry/issues/3326)) ([a31cafe](https://github.com/audiagentic/bigcherry/commit/a31cafec198697d69a88871bca5b8a9dec2130bb))
* **radiance:** stage NemoChonk TP3 ownership and paired deployment trials ([#3317](https://github.com/audiagentic/bigcherry/issues/3317)) ([0134e92](https://github.com/audiagentic/bigcherry/commit/0134e92d1afcda5ffe3374ce4ef161bc79e2ea15))
* **radiance:** stage sparse BF16-key INT8-value cache for Nano ([#3321](https://github.com/audiagentic/bigcherry/issues/3321)) ([e97f85a](https://github.com/audiagentic/bigcherry/commit/e97f85a0d854b95e11ad89f3a586ce0e77893040))
* **release:** pin-triage proposes and verifies anchor repairs ([#3163](https://github.com/audiagentic/bigcherry/issues/3163)) ([e8804ea](https://github.com/audiagentic/bigcherry/commit/e8804ea1329924118214852779479e10ae1f359f))


### Fixes

* **build:** read data files from the build output, not the source worktree ([#3210](https://github.com/audiagentic/bigcherry/issues/3210)) ([2851b61](https://github.com/audiagentic/bigcherry/commit/2851b6176405edf44c5123c0991b73f7fa10ee31))
* **configs:** list libr4d-bc in the single-card Qwen4 IQ4R config, which admission requires ([#3086](https://github.com/audiagentic/bigcherry/issues/3086)) ([b69a07a](https://github.com/audiagentic/bigcherry/commit/b69a07aeed3554f2fc6e8c6113f90c668194650e))
* **configs:** restore decode time between Glimmer prefill chunks ([#3429](https://github.com/audiagentic/bigcherry/issues/3429)) ([197d53a](https://github.com/audiagentic/bigcherry/commit/197d53a5132ab844a5f642bbaead4dbd6e3a77bb))
* **moe-remote:** a combining helper watches its own stream while it waits for chunks ([#3115](https://github.com/audiagentic/bigcherry/issues/3115)) ([3ed0215](https://github.com/audiagentic/bigcherry/commit/3ed0215e2aab3da33323f18f9ade84075eca6ddc))
* **moe-remote:** a native helper marks its chunks on every large request ([#3107](https://github.com/audiagentic/bigcherry/issues/3107)) ([18b6ec8](https://github.com/audiagentic/bigcherry/commit/18b6ec87e497c3422d1201c756a1de3875498ebd))
* **moe-remote:** ask a native lane's progress through a Radiance event, not hipStreamQuery ([#3122](https://github.com/audiagentic/bigcherry/issues/3122)) ([9fc6504](https://github.com/audiagentic/bigcherry/commit/9fc65042ead0a6ab8b0cfdd96a1fae9f20477dab))
* **moe-remote:** native prequeue accepts a layer the engine never declared ([#3133](https://github.com/audiagentic/bigcherry/issues/3133)) ([bd4181c](https://github.com/audiagentic/bigcherry/commit/bd4181c27f7bb51e19ecb3af3430c3454fc51606))
* **moe-remote:** restore replay with serving manifests ([#3179](https://github.com/audiagentic/bigcherry/issues/3179)) ([bf8ef81](https://github.com/audiagentic/bigcherry/commit/bf8ef81aec41e67031f4549a4030551dbda79378))
* **moe-remote:** sync the publish block between its system fence and the sequence stores ([#3111](https://github.com/audiagentic/bigcherry/issues/3111)) ([adf4d63](https://github.com/audiagentic/bigcherry/commit/adf4d638df7c757faa2a17bc00dd65fde1a5f1d6))
* **moe-remote:** the pre-queued front copies every activation scale ([#3116](https://github.com/audiagentic/bigcherry/issues/3116)) ([2c91431](https://github.com/audiagentic/bigcherry/commit/2c91431d3045f31ae6ca4d0acc79950bf3e43c36))
* **moe-remote:** the pre-queued helper stamps a request's start when it is released ([#3100](https://github.com/audiagentic/bigcherry/issues/3100)) ([b250ace](https://github.com/audiagentic/bigcherry/commit/b250ace906a7025e348e3013128a7eb0ece07574))
* owned W4 Gemv kernel keeps the private kernel's FMA contraction under -ffp-contract=off ([#3057](https://github.com/audiagentic/bigcherry/issues/3057)) ([fc866dd](https://github.com/audiagentic/bigcherry/commit/fc866ddd8e368432f899429f048832b41be21325))
* **planning:** repoint loose ends left by the plan clean-up ([#3173](https://github.com/audiagentic/bigcherry/issues/3173)) ([0bd8b3f](https://github.com/audiagentic/bigcherry/commit/0bd8b3fd625d36fd0778d0d44e918f561ecd2bea))
* **radiance:** a port the engine cannot bind does not discard the stored plan ([#3071](https://github.com/audiagentic/bigcherry/issues/3071)) ([9c03527](https://github.com/audiagentic/bigcherry/commit/9c0352767a3ce101a75d6e09b84309ade5b535e4))
* **radiance:** account for compiled Nano kernels in gfx11 coverage ([#3436](https://github.com/audiagentic/bigcherry/issues/3436)) ([dcc207e](https://github.com/audiagentic/bigcherry/commit/dcc207e5081944bfb50b84c61367aa357797054a))
* **radiance:** admit a KV pool below one session again after the refit change ([#3494](https://github.com/audiagentic/bigcherry/issues/3494)) ([3c3a1c4](https://github.com/audiagentic/bigcherry/commit/3c3a1c49b96121a7bac80d4f94adc9965be3ecfe))
* **radiance:** bc-serve records-migrate refuses a --root that is not a directory ([#3063](https://github.com/audiagentic/bigcherry/issues/3063)) ([50746b0](https://github.com/audiagentic/bigcherry/commit/50746b0396d2b12b2bb9433ea948a6656a73a8de))
* **radiance:** bootstrap hybrid helpers across dense gaps and trace Nano prefill ([#3348](https://github.com/audiagentic/bigcherry/issues/3348)) ([f836bd3](https://github.com/audiagentic/bigcherry/commit/f836bd309f972fff970086d6a4bce920746a8100))
* **radiance:** cover masked Nano KV reads and reject invalid TP3 expert shares ([#3337](https://github.com/audiagentic/bigcherry/issues/3337)) ([026e651](https://github.com/audiagentic/bigcherry/commit/026e6519d61a5b0499859b395632e70b468ae804))
* **radiance:** fit a helper's expert budget to the room its card really has ([#3243](https://github.com/audiagentic/bigcherry/issues/3243)) ([40ec4dd](https://github.com/audiagentic/bigcherry/commit/40ec4ddfcd90c7c1acd42902aa7447c7a6a65e45))
* **radiance:** key stored plans by the model's container, not its path and mtime ([#3372](https://github.com/audiagentic/bigcherry/issues/3372)) ([09210e4](https://github.com/audiagentic/bigcherry/commit/09210e442ed14c60d47a6b51dfeb1fcb852c2f6c))
* **radiance:** live expert moves are off unless the config turns them on ([#3442](https://github.com/audiagentic/bigcherry/issues/3442)) ([8cf6681](https://github.com/audiagentic/bigcherry/commit/8cf6681f3528276a8f48ccde15ed868e5a80953b))
* **radiance:** moe-remote takes the SDK the build names, with no system fallback ([#3453](https://github.com/audiagentic/bigcherry/issues/3453)) ([fbbe6af](https://github.com/audiagentic/bigcherry/commit/fbbe6af9fa3cbfad772d4e3b7f6ad2f1ac535048))
* **radiance:** Muse Glimmer 1.5 two-call replies no longer leak channel framing into content (rad0122) ([#3284](https://github.com/audiagentic/bigcherry/issues/3284)) ([e47f49a](https://github.com/audiagentic/bigcherry/commit/e47f49abb369c86e5bd96844fc410b0da722c0a9))
* **radiance:** one card per override kernel library ([#3468](https://github.com/audiagentic/bigcherry/issues/3468)) ([0f82ab7](https://github.com/audiagentic/bigcherry/commit/0f82ab7de19bb78c2c7a1e1feabae8ad5ca75344))
* **radiance:** probe helper layout at the first routed expert ([#3340](https://github.com/audiagentic/bigcherry/issues/3340)) ([b92036e](https://github.com/audiagentic/bigcherry/commit/b92036e54ff7d9b940646a5eb35ec8e382420d3d))
* **radiance:** rad0117 carries the graph-test pins of its grouped MTP head norm ([#3367](https://github.com/audiagentic/bigcherry/issues/3367)) ([643d0a3](https://github.com/audiagentic/bigcherry/commit/643d0a324dbc95dfe2a10e6ef8a86476ea4b6227))
* **radiance:** refit the KV pool to a changed expert ranking instead of measuring again ([#3490](https://github.com/audiagentic/bigcherry/issues/3490)) ([36de7b1](https://github.com/audiagentic/bigcherry/commit/36de7b14c4b4072e696946db7a7d8d077e375649))
* **radiance:** stop passes when VRAM above the baseline is held by no process ([#3261](https://github.com/audiagentic/bigcherry/issues/3261)) ([ebbe25d](https://github.com/audiagentic/bigcherry/commit/ebbe25de9dac80d408a1d4ab8ae340e13ff5acaf))
* **radiance:** the helper's W4 selection takes the owned Gemv row on gfx1100 and gfx1201 ([#3067](https://github.com/audiagentic/bigcherry/issues/3067)) ([523d6a0](https://github.com/audiagentic/bigcherry/commit/523d6a05dc1802bc6f1b9368fbc480255b89f954))
* **radiance:** tier verify checks replicated groups again, and CI runs the memory suite ([#3451](https://github.com/audiagentic/bigcherry/issues/3451)) ([766e5f6](https://github.com/audiagentic/bigcherry/commit/766e5f619cd12b45df70905479a07d1b2f4a36fc))
* **tools:** release builds survive a gateway error and a slow runner ([#3452](https://github.com/audiagentic/bigcherry/issues/3452)) ([1a139c0](https://github.com/audiagentic/bigcherry/commit/1a139c08701f5a9e84c3b87aab0f5e52f88b1ae2))


### Performance

* **configs:** drop the authored host pool seed from the tp2 Qwen4 and single-card Flash-Next configs ([#3016](https://github.com/audiagentic/bigcherry/issues/3016)) ([e1a4a2d](https://github.com/audiagentic/bigcherry/commit/e1a4a2d6a567d307ed2aef490ba2e8b259782db5))
* **configs:** drop the libr4d-bc overlay from the single-card Qwen4 IQ4R kernel list ([#3000](https://github.com/audiagentic/bigcherry/issues/3000)) ([5b3b964](https://github.com/audiagentic/bigcherry/commit/5b3b9642726bebf08525fd138206d0b9077f9460))
* **configs:** Glimmer TP3 uses 8 exchange pieces and verifies drafts in blocks ([#3480](https://github.com/audiagentic/bigcherry/issues/3480)) ([0dcfe0c](https://github.com/audiagentic/bigcherry/commit/0dcfe0c3f9c134d1e33bd85077ef0cf084bdca9e))
* **configs:** let the owner derive the single-card Qwen4 IQ4R host pool ([#3006](https://github.com/audiagentic/bigcherry/issues/3006)) ([503858d](https://github.com/audiagentic/bigcherry/commit/503858d7163e144e8621a5e5c1b293ec32b00477))
* **configs:** serve the single-card Qwen4 IQ4R config with the n-gram table in RAM and an adaptive window ([#2997](https://github.com/audiagentic/bigcherry/issues/2997)) ([8ab800e](https://github.com/audiagentic/bigcherry/commit/8ab800e4f4efd6dd022a033592e74cdf8a6a2cd6))
* **libr3d-bc:** store Qwen4 IQ8R int8 expert weights in 64x128 tiles ([#2984](https://github.com/audiagentic/bigcherry/issues/2984)) ([db2ec42](https://github.com/audiagentic/bigcherry/commit/db2ec42cc94dcbd5e2083955fbb78cb053e1f08e))
* **moe-remote:** native large lanes move only routed rows and publish chunks as they write ([#3136](https://github.com/audiagentic/bigcherry/issues/3136)) ([998dbfa](https://github.com/audiagentic/bigcherry/commit/998dbfaa20c4d72ee2711b51197130834041b623))
* **moe-remote:** prepare a decode-sized merge in one dispatch ([#3124](https://github.com/audiagentic/bigcherry/issues/3124)) ([ae882c9](https://github.com/audiagentic/bigcherry/commit/ae882c9bfbc8a42ffb01fc30b27b999998d950a9))
* **moe-remote:** publish a step's helper requests with one routes pass and one system fence ([#3079](https://github.com/audiagentic/bigcherry/issues/3079)) ([4346544](https://github.com/audiagentic/bigcherry/commit/4346544fe14e49ee0e005b6ffbd55987ca98bcd2))
* **moe-remote:** the finish kernel makes the combined step's tail wait ([#3125](https://github.com/audiagentic/bigcherry/issues/3125)) ([f609405](https://github.com/audiagentic/bigcherry/commit/f6094057d64969ae940247f48c65a238fc0b5d0a))
* owned W4 row gets a streaming Gemv form for M up to 9 ([#3040](https://github.com/audiagentic/bigcherry/issues/3040)) ([2524c8b](https://github.com/audiagentic/bigcherry/commit/2524c8b63f86434575972426c6ed40474cdf059b))
* owned W4 row takes the Gemv form up to M=24 ([#3043](https://github.com/audiagentic/bigcherry/issues/3043)) ([5446af8](https://github.com/audiagentic/bigcherry/commit/5446af8871255959f2d35760ddf1c80511822e2d))
* **radiance:** accelerate Nano MXFP4 experts on gfx11 and extend TP3 qualification ([#3330](https://github.com/audiagentic/bigcherry/issues/3330)) ([eff3f22](https://github.com/audiagentic/bigcherry/commit/eff3f2268c7ec674429b44efdbb7f39b21de6ddd))
* **radiance:** accelerate small Nano expert projections and qualify BF16 capacity ([#3344](https://github.com/audiagentic/bigcherry/issues/3344)) ([8b08010](https://github.com/audiagentic/bigcherry/commit/8b0801077ceb2c129870a8a53e1e0f2774b8bd1f))
* **radiance:** adapt Nano draft depth and keep XTX dot kernels through the router limit ([#3458](https://github.com/audiagentic/bigcherry/issues/3458)) ([77b50a0](https://github.com/audiagentic/bigcherry/commit/77b50a0579030eaaba50257d34a512b72e3591c8))
* **radiance:** exact native gfx1100 form for the h128 gqa-8 int8 global prefill ([#3377](https://github.com/audiagentic/bigcherry/issues/3377)) ([b79dfac](https://github.com/audiagentic/bigcherry/commit/b79dfaccd915a9264e4e61ebe8a793ca18d3906c))
* **radiance:** fused q/k/v multi GEMM for IQ8R group 256 ([#3144](https://github.com/audiagentic/bigcherry/issues/3144)) ([79c37bc](https://github.com/audiagentic/bigcherry/commit/79c37bc9d10b5898769cee06601cda1a2120b5a5))
* **radiance:** helper native lane skips the routing report flush (rad0111, untested) ([#3160](https://github.com/audiagentic/bigcherry/issues/3160)) ([bae58a9](https://github.com/audiagentic/bigcherry/commit/bae58a9338c02f744f943486f8066534a1f1aef7))
* **radiance:** keep Nano experts resident at 1M and verify concurrent decode ([#3334](https://github.com/audiagentic/bigcherry/issues/3334)) ([aa40c6e](https://github.com/audiagentic/bigcherry/commit/aa40c6eb12590d16db784a2d9cb63db3c111e488))
* **radiance:** keep the 256-group int8 GEMM K-parallel above 48 rows on gfx1100 ([#3432](https://github.com/audiagentic/bigcherry/issues/3432)) ([dece868](https://github.com/audiagentic/bigcherry/commit/dece868bbbc6e383b252209eb3cfe2db9d0ae4df))
* **radiance:** stop the IQ8R int8 GEMM spilling registers above 32 rows on gfx1201 ([#3435](https://github.com/audiagentic/bigcherry/issues/3435)) ([1583fee](https://github.com/audiagentic/bigcherry/commit/1583fee49218969c7f82eeaa482268178134926d))
* **radiance:** the W4 GEMV zeroes its own unrouted rows instead of a second dispatch ([#3117](https://github.com/audiagentic/bigcherry/issues/3117)) ([4664dfe](https://github.com/audiagentic/bigcherry/commit/4664dfe9012a4eb3f6be7dac014d7b3f30d8194f))
* **radiance:** W4 many-row GEMM zeroes unrouted rows in its own blocks ([#3145](https://github.com/audiagentic/bigcherry/issues/3145)) ([e0913d2](https://github.com/audiagentic/bigcherry/commit/e0913d28e06f6470cb39f461c6ba2de91f112851))
* **radiance:** W4 row GEMV dispatches routed rows first ([#3151](https://github.com/audiagentic/bigcherry/issues/3151)) ([b7844a8](https://github.com/audiagentic/bigcherry/commit/b7844a84b2e2f0ddad3fd9f43eb7a7bbed4ff25b))
* **radiance:** W4 row GEMV specialised for K and staging overlapped with expert lookup ([#3156](https://github.com/audiagentic/bigcherry/issues/3156)) ([a4abde5](https://github.com/audiagentic/bigcherry/commit/a4abde57565988b4d32bac15d121154f3b4a208b))
* **serving:** derive a zero host pool where the engine card keeps every unowned expert ([#3012](https://github.com/audiagentic/bigcherry/issues/3012)) ([6760145](https://github.com/audiagentic/bigcherry/commit/67601456f879f873277f95585eb960094a159102))
* **serving:** size the host pool without experts the engine card can keep ([#3007](https://github.com/audiagentic/bigcherry/issues/3007)) ([81cd41d](https://github.com/audiagentic/bigcherry/commit/81cd41d247c1e40e5963f127531175e62150892c))

## [2120.3.2](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2120.3.1...bc-radiance-2120.3.2) (2026-12-22)


### Fixes

* **radiance:** refit the KV pool to a changed expert ranking instead of measuring again ([#3490](https://github.com/audiagentic/bigcherry/issues/3490)) ([36de7b1](https://github.com/audiagentic/bigcherry/commit/36de7b14c4b4072e696946db7a7d8d077e375649))

## [2120.3.1](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2120.3.0...bc-radiance-2120.3.1) (2026-12-22)


### Performance

* **configs:** Glimmer TP3 uses 8 exchange pieces and verifies drafts in blocks ([#3480](https://github.com/audiagentic/bigcherry/issues/3480)) ([0dcfe0c](https://github.com/audiagentic/bigcherry/commit/0dcfe0c3f9c134d1e33bd85077ef0cf084bdca9e))

## [2120.3.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2120.2.6...bc-radiance-2120.3.0) (2026-12-22)


### New and changed

* **radiance:** learn expert placement from earlier sessions, off by default ([#3464](https://github.com/audiagentic/bigcherry/issues/3464)) ([5729553](https://github.com/audiagentic/bigcherry/commit/5729553ad5ec224d6cca63cdd6373aa651546f4f))

## [2120.2.6](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2120.2.5...bc-radiance-2120.2.6) (2026-12-22)


### Fixes

* **radiance:** one card per override kernel library ([#3468](https://github.com/audiagentic/bigcherry/issues/3468)) ([0f82ab7](https://github.com/audiagentic/bigcherry/commit/0f82ab7de19bb78c2c7a1e1feabae8ad5ca75344))

## [2120.2.5](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2120.2.4...bc-radiance-2120.2.5) (2026-12-22)


### Fixes

* **radiance:** tier verify checks replicated groups again, and CI runs the memory suite ([#3451](https://github.com/audiagentic/bigcherry/issues/3451)) ([766e5f6](https://github.com/audiagentic/bigcherry/commit/766e5f619cd12b45df70905479a07d1b2f4a36fc))

## [2120.2.4](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2120.2.3...bc-radiance-2120.2.4) (2026-12-22)


### Performance

* **radiance:** adapt Nano draft depth and keep XTX dot kernels through the router limit ([#3458](https://github.com/audiagentic/bigcherry/issues/3458)) ([77b50a0](https://github.com/audiagentic/bigcherry/commit/77b50a0579030eaaba50257d34a512b72e3591c8))

## [2120.2.3](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2120.2.2...bc-radiance-2120.2.3) (2026-12-22)


### Fixes

* **radiance:** moe-remote takes the SDK the build names, with no system fallback ([#3453](https://github.com/audiagentic/bigcherry/issues/3453)) ([fbbe6af](https://github.com/audiagentic/bigcherry/commit/fbbe6af9fa3cbfad772d4e3b7f6ad2f1ac535048))
* **tools:** release builds survive a gateway error and a slow runner ([#3452](https://github.com/audiagentic/bigcherry/issues/3452)) ([1a139c0](https://github.com/audiagentic/bigcherry/commit/1a139c08701f5a9e84c3b87aab0f5e52f88b1ae2))

## [2120.2.2](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2120.2.1...bc-radiance-2120.2.2) (2026-12-22)


### Fixes

* **radiance:** live expert moves are off unless the config turns them on ([#3442](https://github.com/audiagentic/bigcherry/issues/3442)) ([8cf6681](https://github.com/audiagentic/bigcherry/commit/8cf6681f3528276a8f48ccde15ed868e5a80953b))

## [2120.2.1](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2120.2.0...bc-radiance-2120.2.1) (2026-12-22)


### Performance

* **radiance:** stop the IQ8R int8 GEMM spilling registers above 32 rows on gfx1201 ([#3435](https://github.com/audiagentic/bigcherry/issues/3435)) ([1583fee](https://github.com/audiagentic/bigcherry/commit/1583fee49218969c7f82eeaa482268178134926d))

## [2120.2.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2120.1.0...bc-radiance-2120.2.0) (2026-12-22)


### New and changed

* **radiance:** context length defaults and configurable session time limits ([#3433](https://github.com/audiagentic/bigcherry/issues/3433)) ([2b4db62](https://github.com/audiagentic/bigcherry/commit/2b4db6249e387acdd3a73c99e2a17f9ba41358b6))


### Fixes

* **radiance:** account for compiled Nano kernels in gfx11 coverage ([#3436](https://github.com/audiagentic/bigcherry/issues/3436)) ([dcc207e](https://github.com/audiagentic/bigcherry/commit/dcc207e5081944bfb50b84c61367aa357797054a))


### Performance

* **radiance:** keep the 256-group int8 GEMM K-parallel above 48 rows on gfx1100 ([#3432](https://github.com/audiagentic/bigcherry/issues/3432)) ([dece868](https://github.com/audiagentic/bigcherry/commit/dece868bbbc6e383b252209eb3cfe2db9d0ae4df))

## [2120.1.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2120.0.0...bc-radiance-2120.1.0) (2026-12-22)


### New and changed

* **radiance:** serve NemoChonk Nano with resident TP3 experts and block MTP ([#3428](https://github.com/audiagentic/bigcherry/issues/3428)) ([6e3652a](https://github.com/audiagentic/bigcherry/commit/6e3652ae6e3d5273d9626b00f9465cfebe4e6861))


### Fixes

* **configs:** restore decode time between Glimmer prefill chunks ([#3429](https://github.com/audiagentic/bigcherry/issues/3429)) ([197d53a](https://github.com/audiagentic/bigcherry/commit/197d53a5132ab844a5f642bbaead4dbd6e3a77bb))

## [2120.0.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2110.13.0...bc-radiance-2120.0.0) (2026-12-22)


### New and changed

* **radiance:** bump to 2.12.0 and restore Gate E decode performance ([#3414](https://github.com/audiagentic/bigcherry/issues/3414)) ([4187716](https://github.com/audiagentic/bigcherry/commit/4187716eddac4fcd21062537eab5ee9f2a26fb10))

## [2110.13.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2110.12.3...bc-radiance-2110.13.0) (2026-12-22)


### New and changed

* **patch:** promote rad0128_glm10_pipelined_prefill ([#3359](https://github.com/audiagentic/bigcherry/issues/3359)) ([1b3dae6](https://github.com/audiagentic/bigcherry/commit/1b3dae641415287073c98e822bc9a24f471ea57d))
* **radiance:** Glimmer TP2 serves 16/8 KV; both Glimmer configs run at stock power ([#3371](https://github.com/audiagentic/bigcherry/issues/3371)) ([f2e967e](https://github.com/audiagentic/bigcherry/commit/f2e967e41a33ea223af5c7233a13e16202317337))

## [2110.12.3](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2110.12.2...bc-radiance-2110.12.3) (2026-12-22)


### Performance

* **radiance:** exact native gfx1100 form for the h128 gqa-8 int8 global prefill ([#3377](https://github.com/audiagentic/bigcherry/issues/3377)) ([b79dfac](https://github.com/audiagentic/bigcherry/commit/b79dfaccd915a9264e4e61ebe8a793ca18d3906c))

## [2110.12.2](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2110.12.1...bc-radiance-2110.12.2) (2026-12-22)


### Fixes

* **radiance:** key stored plans by the model's container, not its path and mtime ([#3372](https://github.com/audiagentic/bigcherry/issues/3372)) ([09210e4](https://github.com/audiagentic/bigcherry/commit/09210e442ed14c60d47a6b51dfeb1fcb852c2f6c))

## [2110.12.1](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2110.12.0...bc-radiance-2110.12.1) (2026-12-22)


### Fixes

* **radiance:** rad0117 carries the graph-test pins of its grouped MTP head norm ([#3367](https://github.com/audiagentic/bigcherry/issues/3367)) ([643d0a3](https://github.com/audiagentic/bigcherry/commit/643d0a324dbc95dfe2a10e6ef8a86476ea4b6227))

## [2110.12.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2110.11.0...bc-radiance-2110.12.0) (2026-12-21)


### New and changed

* **platform:** review Radiance capabilities and verified tuning receipts offline ([#3354](https://github.com/audiagentic/bigcherry/issues/3354)) ([63e0d0a](https://github.com/audiagentic/bigcherry/commit/63e0d0a924c9cb49b8e7708fb2fede424cb2b4b6))

## [2110.11.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2110.10.4...bc-radiance-2110.11.0) (2026-12-21)


### New and changed

* **radiance:** build the draft coupling kernels for gfx1100 ([#3347](https://github.com/audiagentic/bigcherry/issues/3347)) ([ef59a35](https://github.com/audiagentic/bigcherry/commit/ef59a3552dd6a29c70eeeed640e1fa0fb68c31a7))


### Fixes

* **radiance:** bootstrap hybrid helpers across dense gaps and trace Nano prefill ([#3348](https://github.com/audiagentic/bigcherry/issues/3348)) ([f836bd3](https://github.com/audiagentic/bigcherry/commit/f836bd309f972fff970086d6a4bce920746a8100))

## [2110.10.4](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2110.10.3...bc-radiance-2110.10.4) (2026-12-21)


### Performance

* **radiance:** accelerate small Nano expert projections and qualify BF16 capacity ([#3344](https://github.com/audiagentic/bigcherry/issues/3344)) ([8b08010](https://github.com/audiagentic/bigcherry/commit/8b0801077ceb2c129870a8a53e1e0f2774b8bd1f))

## [2110.10.3](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2110.10.2...bc-radiance-2110.10.3) (2026-12-21)


### Fixes

* **radiance:** probe helper layout at the first routed expert ([#3340](https://github.com/audiagentic/bigcherry/issues/3340)) ([b92036e](https://github.com/audiagentic/bigcherry/commit/b92036e54ff7d9b940646a5eb35ec8e382420d3d))

## [2110.10.2](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2110.10.1...bc-radiance-2110.10.2) (2026-12-21)


### Fixes

* **radiance:** cover masked Nano KV reads and reject invalid TP3 expert shares ([#3337](https://github.com/audiagentic/bigcherry/issues/3337)) ([026e651](https://github.com/audiagentic/bigcherry/commit/026e6519d61a5b0499859b395632e70b468ae804))

## [2110.10.1](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2110.10.0...bc-radiance-2110.10.1) (2026-12-21)


### Performance

* **radiance:** keep Nano experts resident at 1M and verify concurrent decode ([#3334](https://github.com/audiagentic/bigcherry/issues/3334)) ([aa40c6e](https://github.com/audiagentic/bigcherry/commit/aa40c6eb12590d16db784a2d9cb63db3c111e488))

## [2110.10.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2110.9.0...bc-radiance-2110.10.0) (2026-12-21)


### New and changed

* **radiance:** Muse Glimmer serves a packed 16/8 KV cache at head_dim 128 ([#3327](https://github.com/audiagentic/bigcherry/issues/3327)) ([17d35e3](https://github.com/audiagentic/bigcherry/commit/17d35e3a56de287b02d5fde5ac650eff1968b6f5))
* **radiance:** stage native Nano MXFP4 experts on the 6900 helper ([#3326](https://github.com/audiagentic/bigcherry/issues/3326)) ([a31cafe](https://github.com/audiagentic/bigcherry/commit/a31cafec198697d69a88871bca5b8a9dec2130bb))


### Performance

* **radiance:** accelerate Nano MXFP4 experts on gfx11 and extend TP3 qualification ([#3330](https://github.com/audiagentic/bigcherry/issues/3330)) ([eff3f22](https://github.com/audiagentic/bigcherry/commit/eff3f2268c7ec674429b44efdbb7f39b21de6ddd))

## [2110.9.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2110.8.0...bc-radiance-2110.9.0) (2026-12-21)


### New and changed

* **radiance:** load Nano TP3 with uneven vocabulary and complete XTX routing ([#3324](https://github.com/audiagentic/bigcherry/issues/3324)) ([4121304](https://github.com/audiagentic/bigcherry/commit/4121304237c0b5a4b4413dc912e72c281b5e87e4))

## [2110.8.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2110.7.0...bc-radiance-2110.8.0) (2026-12-21)


### New and changed

* **radiance:** stage sparse BF16-key INT8-value cache for Nano ([#3321](https://github.com/audiagentic/bigcherry/issues/3321)) ([e97f85a](https://github.com/audiagentic/bigcherry/commit/e97f85a0d854b95e11ad89f3a586ce0e77893040))

## [2110.7.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2110.6.0...bc-radiance-2110.7.0) (2026-12-21)


### New and changed

* **radiance:** stage NemoChonk TP3 ownership and paired deployment trials ([#3317](https://github.com/audiagentic/bigcherry/issues/3317)) ([0134e92](https://github.com/audiagentic/bigcherry/commit/0134e92d1afcda5ffe3374ce4ef161bc79e2ea15))

## [2110.6.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2110.5.0...bc-radiance-2110.6.0) (2026-12-21)


### New and changed

* **radiance:** bring up NemoChonk TP1 and probe packed MXFP4 decode ([#3310](https://github.com/audiagentic/bigcherry/issues/3310)) ([7faf2ca](https://github.com/audiagentic/bigcherry/commit/7faf2caf87e5c60897ff84e1c2670893c7575188))

## [2110.5.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2110.4.0...bc-radiance-2110.5.0) (2026-12-21)


### New and changed

* **radiance:** Muse Glimmer's window prefill takes the exact native gfx11 form ([#3308](https://github.com/audiagentic/bigcherry/issues/3308)) ([e472b5e](https://github.com/audiagentic/bigcherry/commit/e472b5e483c525dcba68e3ec689e3249f92e1281))

## [2110.4.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2110.3.0...bc-radiance-2110.4.0) (2026-12-21)


### New and changed

* **patch:** promote rad0120_glm03_kvfirst, rad0121_glm04_museglimmer_owned ([#3298](https://github.com/audiagentic/bigcherry/issues/3298)) ([7f049a6](https://github.com/audiagentic/bigcherry/commit/7f049a63fbaf75b36876bf05cb92196891891406))
* **radiance:** exact native gfx1100 global attention for Muse Glimmer (libr3d-bc) ([#3303](https://github.com/audiagentic/bigcherry/issues/3303)) ([223e9d4](https://github.com/audiagentic/bigcherry/commit/223e9d49fe39ed07de93bc0d2e34cead7f882e13))

## [2110.3.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2110.2.1...bc-radiance-2110.3.0) (2026-12-21)


### New and changed

* **radiance:** GLM02 Glimmer 1.5 TP2 config for the two XTX ([#3280](https://github.com/audiagentic/bigcherry/issues/3280)) ([aac98d7](https://github.com/audiagentic/bigcherry/commit/aac98d72793468581e1d02fcfe27021ab7333b8a))

## [2110.2.1](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2110.2.0...bc-radiance-2110.2.1) (2026-12-21)


### Fixes

* **radiance:** Muse Glimmer 1.5 two-call replies no longer leak channel framing into content (rad0122) ([#3284](https://github.com/audiagentic/bigcherry/issues/3284)) ([e47f49a](https://github.com/audiagentic/bigcherry/commit/e47f49abb369c86e5bd96844fc410b0da722c0a9))

## [2110.2.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2110.1.0...bc-radiance-2110.2.0) (2026-12-21)


### New and changed

* **radiance:** GLM02 h128 gqa16 attention rows in libr3d-bc ([#3278](https://github.com/audiagentic/bigcherry/issues/3278)) ([2e2315b](https://github.com/audiagentic/bigcherry/commit/2e2315bee94277d637ea2b7e5355469707ac5d8b))

## [2110.1.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2110.0.0...bc-radiance-2110.1.0) (2026-12-21)


### New and changed

* **radiance:** register h128 GQA 8 attention rows in libr3d-bc for Muse Glimmer (GLM05) ([#3270](https://github.com/audiagentic/bigcherry/issues/3270)) ([f8b51fe](https://github.com/audiagentic/bigcherry/commit/f8b51fe6943c571bf20847e28ff1e8e60b0e4ad5))

## [2110.0.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2090.34.1...bc-radiance-2110.0.0) (2026-12-20)


### New and changed

* **radiance:** bump Radiance 2.9.0 to v2.11.0 (ABI 52) ([#3258](https://github.com/audiagentic/bigcherry/issues/3258)) ([ca0566f](https://github.com/audiagentic/bigcherry/commit/ca0566ffd84fd58c2d22fa30835ec531fc9fb243))

## [2090.34.1](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2090.34.0...bc-radiance-2090.34.1) (2026-12-20)


### Fixes

* **radiance:** stop passes when VRAM above the baseline is held by no process ([#3261](https://github.com/audiagentic/bigcherry/issues/3261)) ([ebbe25d](https://github.com/audiagentic/bigcherry/commit/ebbe25de9dac80d408a1d4ab8ae340e13ff5acaf))

## [2090.34.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2090.33.4...bc-radiance-2090.34.0) (2026-12-20)


### New and changed

* **configs:** 819,200-token sessions on the long Qwen 27B configuration ([361daff](https://github.com/audiagentic/bigcherry/commit/361daffee89125922c66bf17fcc0a33bbb1190e3))

## [2090.33.4](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2090.33.3...bc-radiance-2090.33.4) (2026-12-19)


### Fixes

* **radiance:** fit a helper's expert budget to the room its card really has ([#3243](https://github.com/audiagentic/bigcherry/issues/3243)) ([40ec4dd](https://github.com/audiagentic/bigcherry/commit/40ec4ddfcd90c7c1acd42902aa7447c7a6a65e45))

## [2090.33.3](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2090.33.2...bc-radiance-2090.33.3) (2026-12-19)


### Fixes

* **build:** read data files from the build output, not the source worktree ([#3210](https://github.com/audiagentic/bigcherry/issues/3210)) ([2851b61](https://github.com/audiagentic/bigcherry/commit/2851b6176405edf44c5123c0991b73f7fa10ee31))

## [2090.33.2](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2090.33.1...bc-radiance-2090.33.2) (2026-12-19)


### Performance

* **radiance:** W4 many-row GEMM zeroes unrouted rows in its own blocks ([#3145](https://github.com/audiagentic/bigcherry/issues/3145)) ([e0913d2](https://github.com/audiagentic/bigcherry/commit/e0913d28e06f6470cb39f461c6ba2de91f112851))

## [2090.33.1](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2090.33.0...bc-radiance-2090.33.1) (2026-12-18)


### Fixes

* **moe-remote:** restore replay with serving manifests ([#3179](https://github.com/audiagentic/bigcherry/issues/3179)) ([bf8ef81](https://github.com/audiagentic/bigcherry/commit/bf8ef81aec41e67031f4549a4030551dbda79378))

## [2090.33.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2090.32.0...bc-radiance-2090.33.0) (2026-12-18)


### New and changed

* **moe-remote:** W4NL64 helper lanes run the engine's expert block and pre-queue ([#3104](https://github.com/audiagentic/bigcherry/issues/3104)) ([94c094e](https://github.com/audiagentic/bigcherry/commit/94c094e5e50894c685da39c5b2393936f2b7a8ef))


### Fixes

* **planning:** repoint loose ends left by the plan clean-up ([#3173](https://github.com/audiagentic/bigcherry/issues/3173)) ([0bd8b3f](https://github.com/audiagentic/bigcherry/commit/0bd8b3fd625d36fd0778d0d44e918f561ecd2bea))

## [2090.32.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2090.31.1...bc-radiance-2090.32.0) (2026-12-18)


### New and changed

* **patch:** promote rad0111_moe_route_report_opt_out ([#3169](https://github.com/audiagentic/bigcherry/issues/3169)) ([99617d0](https://github.com/audiagentic/bigcherry/commit/99617d0d3652b72f9ba8f40a55d3831c8f399363))

## [2090.31.1](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2090.31.0...bc-radiance-2090.31.1) (2026-12-18)


### Performance

* **radiance:** helper native lane skips the routing report flush (rad0111, untested) ([#3160](https://github.com/audiagentic/bigcherry/issues/3160)) ([bae58a9](https://github.com/audiagentic/bigcherry/commit/bae58a9338c02f744f943486f8066534a1f1aef7))

## [2090.31.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2090.30.12...bc-radiance-2090.31.0) (2026-12-18)


### New and changed

* **release:** pin-triage proposes and verifies anchor repairs ([#3163](https://github.com/audiagentic/bigcherry/issues/3163)) ([e8804ea](https://github.com/audiagentic/bigcherry/commit/e8804ea1329924118214852779479e10ae1f359f))

## [2090.30.12](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2090.30.11...bc-radiance-2090.30.12) (2026-12-17)


### Performance

* **radiance:** W4 row GEMV specialised for K and staging overlapped with expert lookup ([#3156](https://github.com/audiagentic/bigcherry/issues/3156)) ([a4abde5](https://github.com/audiagentic/bigcherry/commit/a4abde57565988b4d32bac15d121154f3b4a208b))

## [2090.30.11](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2090.30.10...bc-radiance-2090.30.11) (2026-12-17)


### Performance

* **radiance:** W4 row GEMV dispatches routed rows first ([#3151](https://github.com/audiagentic/bigcherry/issues/3151)) ([b7844a8](https://github.com/audiagentic/bigcherry/commit/b7844a84b2e2f0ddad3fd9f43eb7a7bbed4ff25b))

## [2090.30.10](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2090.30.9...bc-radiance-2090.30.10) (2026-12-17)


### Performance

* **radiance:** fused q/k/v multi GEMM for IQ8R group 256 ([#3144](https://github.com/audiagentic/bigcherry/issues/3144)) ([79c37bc](https://github.com/audiagentic/bigcherry/commit/79c37bc9d10b5898769cee06601cda1a2120b5a5))

## [2090.30.9](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2090.30.8...bc-radiance-2090.30.9) (2026-12-17)


### Fixes

* **moe-remote:** native prequeue accepts a layer the engine never declared ([#3133](https://github.com/audiagentic/bigcherry/issues/3133)) ([bd4181c](https://github.com/audiagentic/bigcherry/commit/bd4181c27f7bb51e19ecb3af3430c3454fc51606))


### Performance

* **moe-remote:** native large lanes move only routed rows and publish chunks as they write ([#3136](https://github.com/audiagentic/bigcherry/issues/3136)) ([998dbfa](https://github.com/audiagentic/bigcherry/commit/998dbfaa20c4d72ee2711b51197130834041b623))

## [2090.30.8](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2090.30.7...bc-radiance-2090.30.8) (2026-12-17)


### Fixes

* **moe-remote:** the pre-queued front copies every activation scale ([#3116](https://github.com/audiagentic/bigcherry/issues/3116)) ([2c91431](https://github.com/audiagentic/bigcherry/commit/2c91431d3045f31ae6ca4d0acc79950bf3e43c36))

## [2090.30.7](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2090.30.6...bc-radiance-2090.30.7) (2026-12-17)


### Performance

* **moe-remote:** prepare a decode-sized merge in one dispatch ([#3124](https://github.com/audiagentic/bigcherry/issues/3124)) ([ae882c9](https://github.com/audiagentic/bigcherry/commit/ae882c9bfbc8a42ffb01fc30b27b999998d950a9))
* **moe-remote:** the finish kernel makes the combined step's tail wait ([#3125](https://github.com/audiagentic/bigcherry/issues/3125)) ([f609405](https://github.com/audiagentic/bigcherry/commit/f6094057d64969ae940247f48c65a238fc0b5d0a))

## [2090.30.6](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2090.30.5...bc-radiance-2090.30.6) (2026-12-17)


### Fixes

* **moe-remote:** ask a native lane's progress through a Radiance event, not hipStreamQuery ([#3122](https://github.com/audiagentic/bigcherry/issues/3122)) ([9fc6504](https://github.com/audiagentic/bigcherry/commit/9fc65042ead0a6ab8b0cfdd96a1fae9f20477dab))

## [2090.30.5](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2090.30.4...bc-radiance-2090.30.5) (2026-12-17)


### Performance

* **radiance:** the W4 GEMV zeroes its own unrouted rows instead of a second dispatch ([#3117](https://github.com/audiagentic/bigcherry/issues/3117)) ([4664dfe](https://github.com/audiagentic/bigcherry/commit/4664dfe9012a4eb3f6be7dac014d7b3f30d8194f))

## [2090.30.4](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2090.30.3...bc-radiance-2090.30.4) (2026-12-16)


### Fixes

* **moe-remote:** a combining helper watches its own stream while it waits for chunks ([#3115](https://github.com/audiagentic/bigcherry/issues/3115)) ([3ed0215](https://github.com/audiagentic/bigcherry/commit/3ed0215e2aab3da33323f18f9ade84075eca6ddc))

## [2090.30.3](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2090.30.2...bc-radiance-2090.30.3) (2026-12-16)


### Fixes

* **moe-remote:** sync the publish block between its system fence and the sequence stores ([#3111](https://github.com/audiagentic/bigcherry/issues/3111)) ([adf4d63](https://github.com/audiagentic/bigcherry/commit/adf4d638df7c757faa2a17bc00dd65fde1a5f1d6))

## [2090.30.2](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2090.30.1...bc-radiance-2090.30.2) (2026-12-16)


### Fixes

* **moe-remote:** a native helper marks its chunks on every large request ([#3107](https://github.com/audiagentic/bigcherry/issues/3107)) ([18b6ec8](https://github.com/audiagentic/bigcherry/commit/18b6ec87e497c3422d1201c756a1de3875498ebd))

## [2090.30.1](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2090.30.0...bc-radiance-2090.30.1) (2026-12-16)


### Fixes

* **moe-remote:** the pre-queued helper stamps a request's start when it is released ([#3100](https://github.com/audiagentic/bigcherry/issues/3100)) ([b250ace](https://github.com/audiagentic/bigcherry/commit/b250ace906a7025e348e3013128a7eb0ece07574))

## [2090.30.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2090.29.0...bc-radiance-2090.30.0) (2026-12-16)


### New and changed

* **moe-remote:** the native pre-queue serves several helpers and combine ([#3092](https://github.com/audiagentic/bigcherry/issues/3092)) ([fb08ed6](https://github.com/audiagentic/bigcherry/commit/fb08ed6d092d418d89e594c611cec751c11859b9))

## [2090.29.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2090.28.6...bc-radiance-2090.29.0) (2026-12-16)


### New and changed

* **archs:** a 7900 XTX helper accepts IQ8R experts ([#3088](https://github.com/audiagentic/bigcherry/issues/3088)) ([9331971](https://github.com/audiagentic/bigcherry/commit/9331971459f66805e1c68a55486797375e7e1d4f))

## [2090.28.6](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2090.28.5...bc-radiance-2090.28.6) (2026-12-16)


### Fixes

* **configs:** list libr4d-bc in the single-card Qwen4 IQ4R config, which admission requires ([#3086](https://github.com/audiagentic/bigcherry/issues/3086)) ([b69a07a](https://github.com/audiagentic/bigcherry/commit/b69a07aeed3554f2fc6e8c6113f90c668194650e))

## [2090.28.5](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2090.28.4...bc-radiance-2090.28.5) (2026-12-16)


### Performance

* **moe-remote:** publish a step's helper requests with one routes pass and one system fence ([#3079](https://github.com/audiagentic/bigcherry/issues/3079)) ([4346544](https://github.com/audiagentic/bigcherry/commit/4346544fe14e49ee0e005b6ffbd55987ca98bcd2))

## [2090.28.4](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2090.28.3...bc-radiance-2090.28.4) (2026-12-16)


### Fixes

* **radiance:** a port the engine cannot bind does not discard the stored plan ([#3071](https://github.com/audiagentic/bigcherry/issues/3071)) ([9c03527](https://github.com/audiagentic/bigcherry/commit/9c0352767a3ce101a75d6e09b84309ade5b535e4))

## [2090.28.3](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2090.28.2...bc-radiance-2090.28.3) (2026-12-16)


### Fixes

* **radiance:** the helper's W4 selection takes the owned Gemv row on gfx1100 and gfx1201 ([#3067](https://github.com/audiagentic/bigcherry/issues/3067)) ([523d6a0](https://github.com/audiagentic/bigcherry/commit/523d6a05dc1802bc6f1b9368fbc480255b89f954))

## [2090.28.2](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2090.28.1...bc-radiance-2090.28.2) (2026-12-16)


### Fixes

* **radiance:** bc-serve records-migrate refuses a --root that is not a directory ([#3063](https://github.com/audiagentic/bigcherry/issues/3063)) ([50746b0](https://github.com/audiagentic/bigcherry/commit/50746b0396d2b12b2bb9433ea948a6656a73a8de))

## [2090.28.1](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2090.28.0...bc-radiance-2090.28.1) (2026-12-16)


### Fixes

* owned W4 Gemv kernel keeps the private kernel's FMA contraction under -ffp-contract=off ([#3057](https://github.com/audiagentic/bigcherry/issues/3057)) ([fc866dd](https://github.com/audiagentic/bigcherry/commit/fc866ddd8e368432f899429f048832b41be21325))

## [2090.28.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2090.27.8...bc-radiance-2090.28.0) (2026-12-16)


### New and changed

* libr3d-bc owned W4 Gemv row for gfx1100 ([#3052](https://github.com/audiagentic/bigcherry/issues/3052)) ([ea6a659](https://github.com/audiagentic/bigcherry/commit/ea6a659d4f998a8a511725af6274e3260f9838f5))
* libr4d-bc owned W4 Gemv row for gfx1201 ([#3049](https://github.com/audiagentic/bigcherry/issues/3049)) ([10c6a1e](https://github.com/audiagentic/bigcherry/commit/10c6a1e5ca2334c1dde66efc50488db34a9f0d57))

## [2090.27.8](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2090.27.7...bc-radiance-2090.27.8) (2026-12-16)


### Performance

* owned W4 row takes the Gemv form up to M=24 ([#3043](https://github.com/audiagentic/bigcherry/issues/3043)) ([5446af8](https://github.com/audiagentic/bigcherry/commit/5446af8871255959f2d35760ddf1c80511822e2d))

## [2090.27.7](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2090.27.6...bc-radiance-2090.27.7) (2026-12-16)


### Performance

* owned W4 row gets a streaming Gemv form for M up to 9 ([#3040](https://github.com/audiagentic/bigcherry/issues/3040)) ([2524c8b](https://github.com/audiagentic/bigcherry/commit/2524c8b63f86434575972426c6ed40474cdf059b))

## [2090.27.6](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2090.27.5...bc-radiance-2090.27.6) (2026-12-16)


### Performance

* **configs:** drop the authored host pool seed from the tp2 Qwen4 and single-card Flash-Next configs ([#3016](https://github.com/audiagentic/bigcherry/issues/3016)) ([e1a4a2d](https://github.com/audiagentic/bigcherry/commit/e1a4a2d6a567d307ed2aef490ba2e8b259782db5))

## [2090.27.5](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2090.27.4...bc-radiance-2090.27.5) (2026-12-16)


### Performance

* **serving:** derive a zero host pool where the engine card keeps every unowned expert ([#3012](https://github.com/audiagentic/bigcherry/issues/3012)) ([6760145](https://github.com/audiagentic/bigcherry/commit/67601456f879f873277f95585eb960094a159102))

## [2090.27.4](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2090.27.3...bc-radiance-2090.27.4) (2026-12-16)


### Performance

* **configs:** let the owner derive the single-card Qwen4 IQ4R host pool ([#3006](https://github.com/audiagentic/bigcherry/issues/3006)) ([503858d](https://github.com/audiagentic/bigcherry/commit/503858d7163e144e8621a5e5c1b293ec32b00477))
* **serving:** size the host pool without experts the engine card can keep ([#3007](https://github.com/audiagentic/bigcherry/issues/3007)) ([81cd41d](https://github.com/audiagentic/bigcherry/commit/81cd41d247c1e40e5963f127531175e62150892c))

## [2090.27.3](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2090.27.2...bc-radiance-2090.27.3) (2026-12-16)


### Performance

* **configs:** drop the libr4d-bc overlay from the single-card Qwen4 IQ4R kernel list ([#3000](https://github.com/audiagentic/bigcherry/issues/3000)) ([5b3b964](https://github.com/audiagentic/bigcherry/commit/5b3b9642726bebf08525fd138206d0b9077f9460))

## [2090.27.2](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2090.27.1...bc-radiance-2090.27.2) (2026-12-16)


### Performance

* **configs:** serve the single-card Qwen4 IQ4R config with the n-gram table in RAM and an adaptive window ([#2997](https://github.com/audiagentic/bigcherry/issues/2997)) ([8ab800e](https://github.com/audiagentic/bigcherry/commit/8ab800e4f4efd6dd022a033592e74cdf8a6a2cd6))

## [2090.27.1](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2090.27.0...bc-radiance-2090.27.1) (2026-12-15)


### Performance

* **libr3d-bc:** store Qwen4 IQ8R int8 expert weights in 64x128 tiles ([#2984](https://github.com/audiagentic/bigcherry/issues/2984)) ([db2ec42](https://github.com/audiagentic/bigcherry/commit/db2ec42cc94dcbd5e2083955fbb78cb053e1f08e))

## [2090.27.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2090.26.1...bc-radiance-2090.27.0) (2026-12-15)


### New and changed

* **configs:** ship qwen4-tp2-xtx-iq8r, the measured IQ8R layout without helpers ([#2974](https://github.com/audiagentic/bigcherry/issues/2974)) ([e5b3af8](https://github.com/audiagentic/bigcherry/commit/e5b3af811b4d03899effe6e9d4fa1d0c52ab31c0))

## [2090.26.1](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2090.26.0...bc-radiance-2090.26.1) (2026-12-15)


### Performance

* **moe-remote:** mark a step's routes with one thread group per helper ([#2979](https://github.com/audiagentic/bigcherry/issues/2979)) ([de0be9b](https://github.com/audiagentic/bigcherry/commit/de0be9b7e06b24d4182e1afa897aeecad0cc866b))
* **moe-remote:** split the mailbox merge kernel's columns across blocks ([#2977](https://github.com/audiagentic/bigcherry/issues/2977)) ([83cee48](https://github.com/audiagentic/bigcherry/commit/83cee48838ea67b6959756e8cecac62ee54635bc))

## [2090.26.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2090.25.0...bc-radiance-2090.26.0) (2026-12-15)


### New and changed

* **serving:** derive the tail helper's budget share from calibration records ([#2964](https://github.com/audiagentic/bigcherry/issues/2964)) ([e87bb2b](https://github.com/audiagentic/bigcherry/commit/e87bb2b04a663baca6543264d329f48ce946acae))

## [2090.25.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2090.24.0...bc-radiance-2090.25.0) (2026-12-15)


### New and changed

* **radiance:** diagnostics options time the engine's dispatches (aql-stamp, aql-stamp-out) ([#2943](https://github.com/audiagentic/bigcherry/issues/2943)) ([d1ba598](https://github.com/audiagentic/bigcherry/commit/d1ba598fc464accb8dc3e078605e7a07ca5fbc89))

## [2090.24.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2090.23.2...bc-radiance-2090.24.0) (2026-12-15)


### New and changed

* **radiance:** declare the heat file's form so a raw count file is never read as hot-first ([#2935](https://github.com/audiagentic/bigcherry/issues/2935)) ([ff5148b](https://github.com/audiagentic/bigcherry/commit/ff5148b3da5aea840f95ed8b14c15ad930ae49f3))

## [2090.23.2](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2090.23.1...bc-radiance-2090.23.2) (2026-12-15)


### Fixes

* **radiance:** count each engine-first measure's host pool changes on its own (RUM36) ([#2933](https://github.com/audiagentic/bigcherry/issues/2933)) ([d926f20](https://github.com/audiagentic/bigcherry/commit/d926f20b347819e8b47a23674745e977b5313e74))


### Performance

* **radiance:** upload the native helper's ids and weights from pinned memory ([#2929](https://github.com/audiagentic/bigcherry/issues/2929)) ([f8c90df](https://github.com/audiagentic/bigcherry/commit/f8c90dfb65625976fb0ba6987827d0c37e22ccc7))

## [2090.23.1](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2090.23.0...bc-radiance-2090.23.1) (2026-12-15)


### Fixes

* **radiance:** refuse the helper keys that had no effect and remove the shelved queue warm-up ([#2927](https://github.com/audiagentic/bigcherry/issues/2927)) ([eb5a320](https://github.com/audiagentic/bigcherry/commit/eb5a3206f022415f7e0421cee957f2c9adde9b19))

## [2090.23.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2090.22.3...bc-radiance-2090.23.0) (2026-12-15)


### New and changed

* **radiance:** time the native helper's submission stages in the lane trace (RAD40) ([#2924](https://github.com/audiagentic/bigcherry/issues/2924)) ([0959305](https://github.com/audiagentic/bigcherry/commit/09593050a8f70ce288a8c94c598802d541637a7c))

## [2090.22.3](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2090.22.2...bc-radiance-2090.22.3) (2026-12-15)


### Fixes

* **radiance:** keep the helpers' experts when the engine ranks could hold every one (RUM36) ([#2920](https://github.com/audiagentic/bigcherry/issues/2920)) ([0f2bc85](https://github.com/audiagentic/bigcherry/commit/0f2bc850e8f6f03a3dbf45907f2875369b8107e7))

## [2090.22.2](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2090.22.1...bc-radiance-2090.22.2) (2026-12-15)


### Fixes

* **radiance:** take the helper lane trace in serve --lab-experiment again (ENG05) ([#2917](https://github.com/audiagentic/bigcherry/issues/2917)) ([1196664](https://github.com/audiagentic/bigcherry/commit/1196664b41a8bd9c1d2a56768cfbcc9ac0e36fff))

## [2090.22.1](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2090.22.0...bc-radiance-2090.22.1) (2026-12-15)


### Fixes

* **radiance:** give a remote-MoE helper all of the engine's expert math (RUM38) ([#2914](https://github.com/audiagentic/bigcherry/issues/2914)) ([942b9c7](https://github.com/audiagentic/bigcherry/commit/942b9c7d595928a3e38481b1c73fc7f468c76d6d))

## [2090.22.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2090.21.4...bc-radiance-2090.22.0) (2026-12-15)


### New and changed

* **serving:** find calibration records by card layout and model name ([#2900](https://github.com/audiagentic/bigcherry/issues/2900)) ([5e0686d](https://github.com/audiagentic/bigcherry/commit/5e0686d615a78daefae0d7be0e96f24aeaa01d02))

## [2090.21.4](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2090.21.3...bc-radiance-2090.21.4) (2026-12-15)


### Fixes

* **moe-remote:** helper 0 reads a peer's combine request only after its lane releases it ([#2894](https://github.com/audiagentic/bigcherry/issues/2894)) ([528378b](https://github.com/audiagentic/bigcherry/commit/528378b1824a1a3b766b814a5ba1c3ccae0abd0a))
* **radiance:** a 7900 XTX helper loads libr3d after libr3d-bc ([#2896](https://github.com/audiagentic/bigcherry/issues/2896)) ([864b08b](https://github.com/audiagentic/bigcherry/commit/864b08bf88d6ac452ecb40f87d9222e49574afe4))

## [2090.21.3](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2090.21.2...bc-radiance-2090.21.3) (2026-12-15)


### Fixes

* **moe-remote:** a refused combine names the mismatched field and both values ([#2892](https://github.com/audiagentic/bigcherry/issues/2892)) ([e71369e](https://github.com/audiagentic/bigcherry/commit/e71369e4e1bfc74b508c9fc91ccc944043612818))

## [2090.21.2](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2090.21.1...bc-radiance-2090.21.2) (2026-12-15)


### Fixes

* **serving:** qualify the heat histogram at startup only, so it cannot stop a serving session ([#2888](https://github.com/audiagentic/bigcherry/issues/2888)) ([8adb381](https://github.com/audiagentic/bigcherry/commit/8adb381cd6d326a0e474e4363579c5f7d2bac242))

## [2090.21.1](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2090.21.0...bc-radiance-2090.21.1) (2026-12-15)


### Fixes

* **moe-remote:** the helper selects IQ8R and IQR rows with their own format ([#2887](https://github.com/audiagentic/bigcherry/issues/2887)) ([df2de7c](https://github.com/audiagentic/bigcherry/commit/df2de7c21513d6790e354f899a865f6f54ad6ac4))

## [2090.21.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2090.20.4...bc-radiance-2090.21.0) (2026-12-15)


### New and changed

* **serving:** calibration-migrate converts a calibration store to the one new row form ([#2884](https://github.com/audiagentic/bigcherry/issues/2884)) ([a3ac6e4](https://github.com/audiagentic/bigcherry/commit/a3ac6e46955eb3c0fd6b9a76fe66fd1cc4488049))

## [2090.20.4](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2090.20.3...bc-radiance-2090.20.4) (2026-12-15)


### Fixes

* **serving:** a start never refuses on a calibration store; bad rows and entries are skipped with their reason ([#2881](https://github.com/audiagentic/bigcherry/issues/2881)) ([ddbb182](https://github.com/audiagentic/bigcherry/commit/ddbb182cefc65329e7c85ee621f47fd49b917ab0))

## [2090.20.3](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2090.20.2...bc-radiance-2090.20.3) (2026-12-14)


### Fixes

* **moe-remote:** an IQR device layout may be smaller than the contract size ([#2877](https://github.com/audiagentic/bigcherry/issues/2877)) ([c73cbd3](https://github.com/audiagentic/bigcherry/commit/c73cbd3fbb7bd645da22c7fc388316a00818720a))
* **radiance:** publish the native int8 pair for IQR experts as for IQ8R ([#2878](https://github.com/audiagentic/bigcherry/issues/2878)) ([a339a89](https://github.com/audiagentic/bigcherry/commit/a339a892124ee641a844fd2419cdac6d71280a75))

## [2090.20.2](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2090.20.1...bc-radiance-2090.20.2) (2026-12-14)


### Fixes

* **moe-remote:** IQR helper reads the int8 pair and states a_group to the registry ([#2874](https://github.com/audiagentic/bigcherry/issues/2874)) ([6f2a12a](https://github.com/audiagentic/bigcherry/commit/6f2a12aa3b56419aca51a5fd17adf602a2eebb47))

## [2090.20.1](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2090.20.0...bc-radiance-2090.20.1) (2026-12-14)


### Reverts

* **calibration:** hold observations_per_heat_delta until a validation window gives a qualified record ([#2867](https://github.com/audiagentic/bigcherry/issues/2867)) ([c2b0116](https://github.com/audiagentic/bigcherry/commit/c2b01167732b7798c6cab732af1e41914610886a))

## [2090.20.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2090.19.3...bc-radiance-2090.20.0) (2026-12-14)


### New and changed

* **calibration:** record measured observations per heat delta for min_samples ([#2854](https://github.com/audiagentic/bigcherry/issues/2854)) ([9b57c94](https://github.com/audiagentic/bigcherry/commit/9b57c94960ee9650534873a2c8dd956fe16d360a))

## [2090.19.3](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2090.19.2...bc-radiance-2090.19.3) (2026-12-14)


### Fixes

* **moe-remote:** measure the marginal error over one drift half-life ([#2864](https://github.com/audiagentic/bigcherry/issues/2864)) ([9d8a988](https://github.com/audiagentic/bigcherry/commit/9d8a988a4ab33bdf6dd98786c5aa544d9d45510b))

## [2090.19.2](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2090.19.1...bc-radiance-2090.19.2) (2026-12-14)


### Fixes

* **moe-remote:** measure the quiet-window effect while calibrating; status from the latched view ([#2861](https://github.com/audiagentic/bigcherry/issues/2861)) ([4307618](https://github.com/audiagentic/bigcherry/commit/43076184531b06c27c10a3e74a792aa15fff44ee))

## [2090.19.1](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2090.19.0...bc-radiance-2090.19.1) (2026-12-14)


### Fixes

* **calibration:** marginal error sample size is the decayed heat population ([#2852](https://github.com/audiagentic/bigcherry/issues/2852)) ([941d167](https://github.com/audiagentic/bigcherry/commit/941d1670315b9b6fe0677e4ed64b5249818c1438))

## [2090.19.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2090.18.0...bc-radiance-2090.19.0) (2026-12-14)


### New and changed

* **calibration:** classify effect absence once, structural or timeout ([#2849](https://github.com/audiagentic/bigcherry/issues/2849)) ([a83d32d](https://github.com/audiagentic/bigcherry/commit/a83d32d3aeccd934c7aa31bda1c83d34c1e7fc4c))

## [2090.18.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2090.17.0...bc-radiance-2090.18.0) (2026-12-14)


### New and changed

* **calibration:** report a timeout-settled record as unqualified instead of filing it ([#2847](https://github.com/audiagentic/bigcherry/issues/2847)) ([a7a0777](https://github.com/audiagentic/bigcherry/commit/a7a077719223cfc602b7947574d8b7d72200491c))

## [2090.17.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2090.16.0...bc-radiance-2090.17.0) (2026-12-14)


### New and changed

* **moe-remote:** calibrate-only probe cycle and cost-series rank resolution ([#2843](https://github.com/audiagentic/bigcherry/issues/2843)) ([472d950](https://github.com/audiagentic/bigcherry/commit/472d9503917c2e135384e6053f9a8e32258ebf0c))

## [2090.16.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2090.15.0...bc-radiance-2090.16.0) (2026-12-14)


### New and changed

* **moe-remote:** calibration latch holds coherent groups and invalidates them on a source reset ([#2839](https://github.com/audiagentic/bigcherry/issues/2839)) ([6ee8d41](https://github.com/audiagentic/bigcherry/commit/6ee8d41901c8536d0a2e64fd833ec6885213f460))

## [2090.15.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2090.14.0...bc-radiance-2090.15.0) (2026-12-14)


### New and changed

* **moe-remote:** calibration settles when each drift-derived quantity has held, not all at one instant ([#2833](https://github.com/audiagentic/bigcherry/issues/2833)) ([c049365](https://github.com/audiagentic/bigcherry/commit/c04936559f5e1df2759144f0166080ee7ef9673e))

## [2090.14.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2090.13.1...bc-radiance-2090.14.0) (2026-12-14)


### New and changed

* **serving:** bc-serve calibrate logs the helper's calibration progress to the owner log ([#2831](https://github.com/audiagentic/bigcherry/issues/2831)) ([d6369f0](https://github.com/audiagentic/bigcherry/commit/d6369f06849dd9623c0d8f608260b82447811dbe))

## [2090.13.1](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2090.13.0...bc-radiance-2090.13.1) (2026-12-14)


### Fixes

* **serving:** calibrate seeds a zero-byte store with the empty-store header ([#2824](https://github.com/audiagentic/bigcherry/issues/2824)) ([b58fe38](https://github.com/audiagentic/bigcherry/commit/b58fe384b133a37b122714ec860ddca9ba1c6d6c))

## [2090.13.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2090.12.0...bc-radiance-2090.13.0) (2026-12-14)


### New and changed

* **serving:** bc-serve calibrate records the live-placement calibration into a named store ([#2819](https://github.com/audiagentic/bigcherry/issues/2819)) ([6d9f90a](https://github.com/audiagentic/bigcherry/commit/6d9f90aeff9940c6ce3559e627521fac9cae212e))

## [2090.12.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2090.11.1...bc-radiance-2090.12.0) (2026-12-14)


### New and changed

* **moe-remote:** the helper's stop line names what asked it to stop ([#2817](https://github.com/audiagentic/bigcherry/issues/2817)) ([dab0f99](https://github.com/audiagentic/bigcherry/commit/dab0f99a5afb701a53e8cbf936455871dd60d3dd))

## [2090.11.1](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2090.11.0...bc-radiance-2090.11.1) (2026-12-14)


### Fixes

* **radiance:** restore libr3d-bc hc_write_read_e4m3_bc so Qwen4's hc weights have one form ([#2813](https://github.com/audiagentic/bigcherry/issues/2813)) ([0e5f0d9](https://github.com/audiagentic/bigcherry/commit/0e5f0d966861330818762ded543b914543c43f1c))

## [2090.11.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2090.10.0...bc-radiance-2090.11.0) (2026-12-14)


### New and changed

* **moe-remote:** serve IQR-V4 experts as a native helper format ([#2811](https://github.com/audiagentic/bigcherry/issues/2811)) ([9a9617f](https://github.com/audiagentic/bigcherry/commit/9a9617f7874aa6da6f95247b67220cde64e969ac))
* **serving:** engine-first re-reserves the count the remeasure held, once, else falls back ([#2809](https://github.com/audiagentic/bigcherry/issues/2809)) ([48bc7e1](https://github.com/audiagentic/bigcherry/commit/48bc7e1ef4995c164f49f1c21daf086587777a0e))

## [2090.10.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2090.9.0...bc-radiance-2090.10.0) (2026-12-14)


### New and changed

* **serving:** the expert reader takes IQR-V4 gate+up and down with their own trellis run (RUM38 slice 2) ([#2807](https://github.com/audiagentic/bigcherry/issues/2807)) ([15d2881](https://github.com/audiagentic/bigcherry/commit/15d2881408ea0689e6a1848feac19c301adad15b))

## [2090.9.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2090.8.1...bc-radiance-2090.9.0) (2026-12-14)


### New and changed

* **serving:** engine-first expert residency derived from measured ranks (RUM36 slice 2) ([#2801](https://github.com/audiagentic/bigcherry/issues/2801)) ([5408c8d](https://github.com/audiagentic/bigcherry/commit/5408c8d823c189d0a6324d5f8b81b7df07123e84))

## [2090.8.1](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2090.8.0...bc-radiance-2090.8.1) (2026-12-13)


### Fixes

* **radiance:** a dense model's rank receipt carries unit 0 and decodes, reserving no experts ([#2797](https://github.com/audiagentic/bigcherry/issues/2797)) ([008ec44](https://github.com/audiagentic/bigcherry/commit/008ec448d89485fe6e2aea352ed9fb5a227fe4d9))

## [2090.8.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2090.7.6...bc-radiance-2090.8.0) (2026-12-13)


### New and changed

* **radiance:** rad0011 records each rank's expert plane and routed expert unit (RUM36 facts) ([#2788](https://github.com/audiagentic/bigcherry/issues/2788)) ([1ed7162](https://github.com/audiagentic/bigcherry/commit/1ed7162be56becb071d327e83ac546a1c0f96345))

## [2090.7.6](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2090.7.5...bc-radiance-2090.7.6) (2026-12-13)


### Fixes

* **radiance:** shipped configs name libgeneric with libgeneric_gfx11, behind the chip libraries ([#2786](https://github.com/audiagentic/bigcherry/issues/2786)) ([29374b4](https://github.com/audiagentic/bigcherry/commit/29374b41d52591c6f1193bd4ce0c6b6e4f39b494))
* **radiance:** the gfx1030 helper resolves its MoE pins from libr2d-bc ([#2784](https://github.com/audiagentic/bigcherry/issues/2784)) ([8b9b263](https://github.com/audiagentic/bigcherry/commit/8b9b263a7d22f7c4ce62b849505a47193fb42ee0))

## [2090.7.5](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2090.7.4...bc-radiance-2090.7.5) (2026-12-13)


### Fixes

* **radiance:** list libr3d in every shipped config that names libr3d-bc ([#2781](https://github.com/audiagentic/bigcherry/issues/2781)) ([14902bc](https://github.com/audiagentic/bigcherry/commit/14902bcd90489c0ca5dde9be0848c320fdfbc02e))

## [2090.7.4](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2090.7.3...bc-radiance-2090.7.4) (2026-12-13)


### Fixes

* **radiance:** helper skips a library without the config entry if another took it ([#2779](https://github.com/audiagentic/bigcherry/issues/2779)) ([a693144](https://github.com/audiagentic/bigcherry/commit/a6931441c5ed4d6302498609f35dda9d625b6cda))

## [2090.7.3](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2090.7.2...bc-radiance-2090.7.3) (2026-12-13)


### Fixes

* **radiance:** libr2d-bc declares the quantiser's op schema ([#2777](https://github.com/audiagentic/bigcherry/issues/2777)) ([5c35f05](https://github.com/audiagentic/bigcherry/commit/5c35f05dfd8fa056d24f35cad720ef29c3cb02c4))

## [2090.7.2](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2090.7.1...bc-radiance-2090.7.2) (2026-12-13)


### Fixes

* **lab:** unit harness selftest edit anchors follow the pinned selftest ([#2773](https://github.com/audiagentic/bigcherry/issues/2773)) ([e206e6c](https://github.com/audiagentic/bigcherry/commit/e206e6cce2a9d841ecc1c9e89c53582c19ce0482))

## [2090.7.1](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2090.7.0...bc-radiance-2090.7.1) (2026-12-12)


### Fixes

* **radiance:** the helper matches each named kernel library to a loaded one instead of counting them ([#2740](https://github.com/audiagentic/bigcherry/issues/2740)) ([23f95ed](https://github.com/audiagentic/bigcherry/commit/23f95ed11c301f9c9c919f93a238383c0958fe51))

## [2090.7.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2090.6.4...bc-radiance-2090.7.0) (2026-12-12)


### New and changed

* **radiance:** typed diagnostics options set the engine's op oracle (x-bigcherry.diagnostics.op-oracle, op-oracle-from, op-oracle-max) ([#2730](https://github.com/audiagentic/bigcherry/issues/2730)) ([377eced](https://github.com/audiagentic/bigcherry/commit/377eced39edbe174422baf74b651ee05d252f6c8))

## [2090.6.4](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2090.6.3...bc-radiance-2090.6.4) (2026-12-12)


### Fixes

* **radiance:** the typed engine env bindings are in the engine's environment at exec (RADIANCE_LOG is read before the engine applies its admission) ([#2724](https://github.com/audiagentic/bigcherry/issues/2724)) ([0714346](https://github.com/audiagentic/bigcherry/commit/0714346f75fb7ffc28d9174467e23eec99da292c))

## [2090.6.3](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2090.6.2...bc-radiance-2090.6.3) (2026-12-12)


### Fixes

* **radiance:** the helper configures only the libraries its configuration names ([#2721](https://github.com/audiagentic/bigcherry/issues/2721)) ([b41de64](https://github.com/audiagentic/bigcherry/commit/b41de641c17e3a5666f1a9b9f5fd06e1f7498107))

## [2090.6.2](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2090.6.1...bc-radiance-2090.6.2) (2026-12-12)


### Fixes

* **radiance:** helper leaves out an imported generic build for another card family ([#2719](https://github.com/audiagentic/bigcherry/issues/2719)) ([f9ee4b6](https://github.com/audiagentic/bigcherry/commit/f9ee4b67473a28062cad984ac9dd8683e4253246))

## [2090.6.1](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2090.6.0...bc-radiance-2090.6.1) (2026-12-12)


### Fixes

* **radiance:** restore the 8-rank exact collective row removed with the unreached rows ([#2717](https://github.com/audiagentic/bigcherry/issues/2717)) ([c52c3b4](https://github.com/audiagentic/bigcherry/commit/c52c3b459e31d2fbba6d148600af0714df6fa6ac))

## [2090.6.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2090.5.0...bc-radiance-2090.6.0) (2026-12-12)


### New and changed

* **radiance:** typed diagnostics options set the engine's buffer probe and log level (x-bigcherry.diagnostics.probe-buffers, log-level) ([#2714](https://github.com/audiagentic/bigcherry/issues/2714)) ([b55dfb5](https://github.com/audiagentic/bigcherry/commit/b55dfb5fe621847d4fc85692b5e85f61bb343a2c))

## [2090.5.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2090.4.0...bc-radiance-2090.5.0) (2026-12-11)


### New and changed

* **radiance:** serve DeepSeek rows on gfx1100 through libr3d-bc ([#2693](https://github.com/audiagentic/bigcherry/issues/2693)) ([ad4530b](https://github.com/audiagentic/bigcherry/commit/ad4530b0deace84d38688907ea68abfedd926e20))


### Fixes

* **radiance:** recheck host room after the helpers are up ([#2701](https://github.com/audiagentic/bigcherry/issues/2701)) ([631f4f3](https://github.com/audiagentic/bigcherry/commit/631f4f3159e46fd8782ca22cf9d85ed5e140270d))

## [2090.4.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2090.3.1...bc-radiance-2090.4.0) (2026-12-11)


### New and changed

* **radiance:** build native libr2d for gfx1030 (RUM32 D2-1) ([#2698](https://github.com/audiagentic/bigcherry/issues/2698)) ([c07bc36](https://github.com/audiagentic/bigcherry/commit/c07bc3615538aba12b8c6a4325e4aaf4efb6d3c9))

## [2090.3.1](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2090.3.0...bc-radiance-2090.3.1) (2026-12-11)


### Fixes

* **radiance:** host restore plan stops before the deepest surviving snapshot ([#2673](https://github.com/audiagentic/bigcherry/issues/2673)) ([b320098](https://github.com/audiagentic/bigcherry/commit/b3200986f47d3d81c31ac3b10f8082fca075e9d2))

## [2090.3.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2090.2.0...bc-radiance-2090.3.0) (2026-12-10)


### New and changed

* **radiance:** lab-experiment takes an observe-mode epoch cycle; evidence for the prequeue under epoch cycles (RHP11) ([#2666](https://github.com/audiagentic/bigcherry/issues/2666)) ([f393652](https://github.com/audiagentic/bigcherry/commit/f3936525a72c2f07b1aaf5c3599418a7b334148e))

## [2090.2.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2090.1.0...bc-radiance-2090.2.0) (2026-12-10)


### New and changed

* **radiance:** the native prequeue follows a committed placement epoch (RHP11) ([#2662](https://github.com/audiagentic/bigcherry/issues/2662)) ([d52e6f9](https://github.com/audiagentic/bigcherry/commit/d52e6f903d00e19839fe9f3aa4b8a73b5ddedfdf))


### Reverts

* **radiance:** restore single-pass planning, the RUM36 two-pass breaks Flash-Next ([#2660](https://github.com/audiagentic/bigcherry/issues/2660)) ([5d5bc88](https://github.com/audiagentic/bigcherry/commit/5d5bc88712194805d7e043ec7e0abfe6326cedb8))

## [2090.1.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2090.0.0...bc-radiance-2090.1.0) (2026-12-10)


### New and changed

* **radiance:** engine-first expert ownership, two-pass session on per-rank room facts (RUM36) ([#2651](https://github.com/audiagentic/bigcherry/issues/2651)) ([8aeeb5f](https://github.com/audiagentic/bigcherry/commit/8aeeb5ffe7775931e8411007753ff71ba9fe238c))

## [2090.0.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2080.3.1...bc-radiance-2090.0.0) (2026-12-10)


### New and changed

* **radiance:** pin v2.9.0 ([#2648](https://github.com/audiagentic/bigcherry/issues/2648)) ([48a3271](https://github.com/audiagentic/bigcherry/commit/48a327164a593880d692a567ca9f3165b2c03db5))

## [2080.3.1](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2080.3.0...bc-radiance-2080.3.1) (2026-12-10)


### Fixes

* **serving:** bc-serve measures again when the engine refuses a stored plan with the typed BC_CFG_PLAN_MISMATCH ([#2640](https://github.com/audiagentic/bigcherry/issues/2640)) ([b3e443c](https://github.com/audiagentic/bigcherry/commit/b3e443c298fda09279f57728a552e06de5480d0f))

## [2080.3.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2080.2.1...bc-radiance-2080.3.0) (2026-12-10)


### New and changed

* **radiance:** the kernel tune pin is a typed launcher env export (x-bigcherry.tuning.tune-pin -&gt; RADIANCE_TUNE); rad0022 retired ([#2629](https://github.com/audiagentic/bigcherry/issues/2629)) ([f66526c](https://github.com/audiagentic/bigcherry/commit/f66526cf1f1055f6053abe26b2ee92268afa3eb3))

## [2080.2.1](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2080.2.0...bc-radiance-2080.2.1) (2026-12-10)


### Fixes

* **radiance:** rad0082 dead sweep removes both sites through the subtree removal (RUM49) ([#2621](https://github.com/audiagentic/bigcherry/issues/2621)) ([165fa89](https://github.com/audiagentic/bigcherry/commit/165fa8912c44d165c675a23ca5a606b880e15526))

## [2080.2.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2080.1.0...bc-radiance-2080.2.0) (2026-12-10)


### New and changed

* **patch:** promote rad0101_qwen4_whole_expert_split ([#2616](https://github.com/audiagentic/bigcherry/issues/2616)) ([52ad2b5](https://github.com/audiagentic/bigcherry/commit/52ad2b53915a6cb12d9f04e554afa28bbb47e0cf))

## [2080.1.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2080.0.0...bc-radiance-2080.1.0) (2026-12-10)


### New and changed

* **patch:** promote rad0102_native_device_weight_tables ([#2611](https://github.com/audiagentic/bigcherry/issues/2611)) ([b1b3861](https://github.com/audiagentic/bigcherry/commit/b1b3861d643617ccc0cc58c29046161f00e6daa3))

## [2080.0.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2070.6.0...bc-radiance-2080.0.0) (2026-12-10)


### New and changed

* **radiance:** typed handoff.prequeue (auto|off) replaces the native prequeue build option ([#2604](https://github.com/audiagentic/bigcherry/issues/2604)) ([5586258](https://github.com/audiagentic/bigcherry/commit/5586258a372ed4f331228b96e8126b93d571dba1))

## [2070.6.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2070.5.1...bc-radiance-2070.6.0) (2026-12-09)


### New and changed

* **radiance:** refuse a bad expert-split at plan time against the model's expert count ([#2595](https://github.com/audiagentic/bigcherry/issues/2595)) ([c5b86e6](https://github.com/audiagentic/bigcherry/commit/c5b86e6dd19602484a734ab55f8dae380ea90149))

## [2070.5.1](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2070.5.0...bc-radiance-2070.5.1) (2026-12-09)


### Fixes

* **radiance:** publish remote-MoE layer maps without holding declare for helper consumption ([#2593](https://github.com/audiagentic/bigcherry/issues/2593)) ([6798c9b](https://github.com/audiagentic/bigcherry/commit/6798c9b4b51ad5249597686102eeaa64bbe27e81))

## [2070.5.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2070.4.0...bc-radiance-2070.5.0) (2026-12-09)


### New and changed

* **patch:** promote rad0108_gdn_update_scalar_bound_fused_norm ([#2584](https://github.com/audiagentic/bigcherry/issues/2584)) ([3636989](https://github.com/audiagentic/bigcherry/commit/36369895c4c125fef0e7a1d033ea769c9a6c639e))

## [2070.4.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2070.3.1...bc-radiance-2070.4.0) (2026-12-09)


### New and changed

* **patch:** promote rad0107_gdn_update_scalar_bound ([#2572](https://github.com/audiagentic/bigcherry/issues/2572)) ([6de15ff](https://github.com/audiagentic/bigcherry/commit/6de15ff1971c9cb759f73530a50a2d4e74ed9d0e))

## [2070.3.1](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2070.3.0...bc-radiance-2070.3.1) (2026-12-09)


### Performance

* **radiance:** one prepare dispatch for the fused-gather inject op (RHP25) ([#2565](https://github.com/audiagentic/bigcherry/issues/2565)) ([fd47a08](https://github.com/audiagentic/bigcherry/commit/fd47a08da369f78efdd9f5050a0e1842c0df8866))

## [2070.3.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2070.2.0...bc-radiance-2070.3.0) (2026-12-09)


### New and changed

* **radiance:** drop a derived route histogram nothing consumes (RHP24) ([#2556](https://github.com/audiagentic/bigcherry/issues/2556)) ([3213918](https://github.com/audiagentic/bigcherry/commit/321391815b0b9a4a77c8753a2aba49bfdff02c82))

## [2070.2.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2070.1.0...bc-radiance-2070.2.0) (2026-12-09)


### New and changed

* **radiance:** route observer promoted; histogram runs prune and count every layer (RHP24) ([#2550](https://github.com/audiagentic/bigcherry/issues/2550)) ([f58394d](https://github.com/audiagentic/bigcherry/commit/f58394d82ed54645d6f468e8d49757b7a2a2841e))

## [2070.1.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2070.0.0...bc-radiance-2070.1.0) (2026-12-09)


### New and changed

* **radiance:** route observer extension point as an experiment (rad0106, RHP24) ([#2547](https://github.com/audiagentic/bigcherry/issues/2547)) ([073b7ca](https://github.com/audiagentic/bigcherry/commit/073b7ca63c97a45d0e1a0b48c48208a528a4a92b))

## [2070.0.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2060.8.4...bc-radiance-2070.0.0) (2026-12-09)


### New and changed

* **radiance:** pin v2.7.0 ([#2531](https://github.com/audiagentic/bigcherry/issues/2531)) ([dae7bbd](https://github.com/audiagentic/bigcherry/commit/dae7bbd944687f9cc17e77a2fa880edfbb05f039))

## [2060.8.4](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2060.8.3...bc-radiance-2060.8.4) (2026-12-09)


### Performance

* **radiance:** remote MoE always prunes local-only layers from the graph (+12.8% Qwen4 decode) ([#2530](https://github.com/audiagentic/bigcherry/issues/2530)) ([5296b71](https://github.com/audiagentic/bigcherry/commit/5296b71c3a3f84165ae06cc0d3d2a77346c794cd))

## [2060.8.3](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2060.8.2...bc-radiance-2060.8.3) (2026-12-09)


### Performance

* **radiance:** 27B TP3 drafts 7 tokens for one request, 3 from two ([#2522](https://github.com/audiagentic/bigcherry/issues/2522)) ([2f82161](https://github.com/audiagentic/bigcherry/commit/2f821611f3870cab2bbd3c3a54fd4b85ba81dfd3))

## [2060.8.2](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2060.8.1...bc-radiance-2060.8.2) (2026-12-08)


### Fixes

* **radiance:** prune remote MoE operators from local-only layers; restore Qwen4's int8 MoE rows ([#2511](https://github.com/audiagentic/bigcherry/issues/2511)) ([8ea046e](https://github.com/audiagentic/bigcherry/commit/8ea046e104978d11e62a9fd38bb10dd8450570b4))

## [2060.8.1](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2060.8.0...bc-radiance-2060.8.1) (2026-12-08)


### Fixes

* **radiance:** rewind the native prequeue claim after a drained park ([#2503](https://github.com/audiagentic/bigcherry/issues/2503)) ([4415b91](https://github.com/audiagentic/bigcherry/commit/4415b91fdfa12032773da6398f8155db8756321f))

## [2060.8.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2060.7.0...bc-radiance-2060.8.0) (2026-12-08)


### New and changed

* **radiance:** remove libr3; libr3d-bc serves gfx1100 (RCS29 S14) ([#2490](https://github.com/audiagentic/bigcherry/issues/2490)) ([9cccc50](https://github.com/audiagentic/bigcherry/commit/9cccc50034aa8a3f879dfa0e08eaab9df86755e8))

## [2060.7.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2060.6.0...bc-radiance-2060.7.0) (2026-12-08)


### New and changed

* **radiance:** opt-in native IQ8R prequeue helper caller (ENG11 stage 1) ([#2484](https://github.com/audiagentic/bigcherry/issues/2484)) ([0fead0c](https://github.com/audiagentic/bigcherry/commit/0fead0cfccf757526509aa127e15e7e553581855))

## [2060.6.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2060.5.0...bc-radiance-2060.6.0) (2026-12-08)


### New and changed

* **radiance:** opt-in DFlash2 candidate capture and offline tree-gain estimate (ENG14) ([#2487](https://github.com/audiagentic/bigcherry/issues/2487)) ([3a0d351](https://github.com/audiagentic/bigcherry/commit/3a0d3510cbe6f4a9a87d3d43c8666ca3ed7c0497))

## [2060.5.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2060.4.0...bc-radiance-2060.5.0) (2026-12-08)


### New and changed

* **radiance:** opt-in Qwen4 tree admission guard and tree-attention declaration (ENG12) ([#2482](https://github.com/audiagentic/bigcherry/issues/2482)) ([7f5616f](https://github.com/audiagentic/bigcherry/commit/7f5616fd68afa7c7204a082f0c0c78429a6d0197))

## [2060.4.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2060.3.2...bc-radiance-2060.4.0) (2026-12-08)


### New and changed

* **radiance:** staged inputs for the managed Qwen4 d3 baseline (ENG11) ([#2481](https://github.com/audiagentic/bigcherry/issues/2481)) ([fe21865](https://github.com/audiagentic/bigcherry/commit/fe21865df348ceccecaf63177fbc674092465ea8))

## [2060.3.2](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2060.3.1...bc-radiance-2060.3.2) (2026-12-08)


### Fixes

* **libr3d-bc:** a kernel list without libr3 keeps its generic rows (RCS29) ([#2466](https://github.com/audiagentic/bigcherry/issues/2466)) ([a1d55cd](https://github.com/audiagentic/bigcherry/commit/a1d55cdc058bb94cfbaa7497873118c33d1fff43))

## [2060.3.1](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2060.3.0...bc-radiance-2060.3.1) (2026-12-08)


### Fixes

* **radiance:** libr3d-bc's collective rows match libr4d for mixed-card ranks (RCS29) ([#2475](https://github.com/audiagentic/bigcherry/issues/2475)) ([1547ac7](https://github.com/audiagentic/bigcherry/commit/1547ac739803459b0751f669c4267a15785a92f3))

## [2060.3.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2060.2.1...bc-radiance-2060.3.0) (2026-12-08)


### New and changed

* **radiance:** libr3d-bc declares libr3's op schemas itself (RCS29) ([#2463](https://github.com/audiagentic/bigcherry/issues/2463)) ([c3adba5](https://github.com/audiagentic/bigcherry/commit/c3adba5bbef5f919b03de9d1c059adf9c4057d25))

## [2060.2.1](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2060.2.0...bc-radiance-2060.2.1) (2026-12-08)


### Fixes

* **libr3d-bc:** had_quant_act_fp8_bc uses libr4d's row, not a launcher that rescales twice ([#2458](https://github.com/audiagentic/bigcherry/issues/2458)) ([d82d93f](https://github.com/audiagentic/bigcherry/commit/d82d93f66431b22239f40c09ac9dd587539944a2))

## [2060.2.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2060.1.0...bc-radiance-2060.2.0) (2026-12-08)


### New and changed

* **radiance:** register experimental device-owned weight tables ([#2454](https://github.com/audiagentic/bigcherry/issues/2454)) ([538023f](https://github.com/audiagentic/bigcherry/commit/538023ffb954e7a96b9e848d4440ad2f14dd8ba7))

## [2060.1.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2060.0.10...bc-radiance-2060.1.0) (2026-12-08)


### New and changed

* **radiance:** prepare opt-in Qwen4 whole-expert ownership ([#2453](https://github.com/audiagentic/bigcherry/issues/2453)) ([4bcb271](https://github.com/audiagentic/bigcherry/commit/4bcb2712cce1cfa1f69e589f148a8c918ec316be))

## [2060.0.10](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2060.0.9...bc-radiance-2060.0.10) (2026-12-08)


### Fixes

* **radiance:** consolidate Qwen4 helper accounting and admission checks ([#2445](https://github.com/audiagentic/bigcherry/issues/2445)) ([e158fd5](https://github.com/audiagentic/bigcherry/commit/e158fd581662f2db6cdaa4a9000ac0e6af3bee4f))

## [2060.0.9](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2060.0.8...bc-radiance-2060.0.9) (2026-12-08)


### Fixes

* **radiance:** admit configured helper small-lane classes ([#2441](https://github.com/audiagentic/bigcherry/issues/2441)) ([bc0eae5](https://github.com/audiagentic/bigcherry/commit/bc0eae576a190d180677e849e8dae2d8f09aeadf))

## [2060.0.8](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2060.0.7...bc-radiance-2060.0.8) (2026-12-08)


### Fixes

* **radiance:** stop answers only after the engine's cards released their VRAM ([#2417](https://github.com/audiagentic/bigcherry/issues/2417)) ([e3df4a2](https://github.com/audiagentic/bigcherry/commit/e3df4a24ef142acb8eda7853c435740866d0c20a))

## [2060.0.7](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2060.0.6...bc-radiance-2060.0.7) (2026-12-08)


### Fixes

* **build:** the build plan id covers the shim headers and r3_rewrite.py the components compile with ([#2419](https://github.com/audiagentic/bigcherry/issues/2419)) ([21de9c1](https://github.com/audiagentic/bigcherry/commit/21de9c10fa257a63893fec823ca54d70818681ae))

## [2060.0.6](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2060.0.5...bc-radiance-2060.0.6) (2026-12-07)


### Fixes

* **radiance:** key the stored plan on every native YAML option the engine states ([#2410](https://github.com/audiagentic/bigcherry/issues/2410)) ([d077270](https://github.com/audiagentic/bigcherry/commit/d077270f9e0b400d95441e46794efe2344ad6e73))
* **radiance:** the replay room VRAM refusal names the rank, card and both figures ([#2413](https://github.com/audiagentic/bigcherry/issues/2413)) ([f27e5ed](https://github.com/audiagentic/bigcherry/commit/f27e5ed3710f4971f9f59cf10e5a0be2c92b8592))

## [2060.0.5](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2060.0.4...bc-radiance-2060.0.5) (2026-12-07)


### Fixes

* **radiance:** an encoder pass needs no remote-MoE admission ticket ([#2400](https://github.com/audiagentic/bigcherry/issues/2400)) ([451ef46](https://github.com/audiagentic/bigcherry/commit/451ef46389148a6572b0ac53ae2c5e3d42e958b1))

## [2060.0.4](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2060.0.3...bc-radiance-2060.0.4) (2026-12-07)


### Fixes

* **radiance:** enforce libr3d-bc registry parity in component CI ([#2397](https://github.com/audiagentic/bigcherry/issues/2397)) ([4847759](https://github.com/audiagentic/bigcherry/commit/48477599b45b571709067d617678fae51c602d6a))

## [2060.0.3](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2060.0.2...bc-radiance-2060.0.3) (2026-12-07)


### Fixes

* **radiance:** hc_read_e4m3_bc chains like the libr3 row it replaces (Qwen4 decode +4.3%) ([#2394](https://github.com/audiagentic/bigcherry/issues/2394)) ([f4de6c6](https://github.com/audiagentic/bigcherry/commit/f4de6c68d74524a2d1f9070430f6b4589674344d))

## [2060.0.2](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2060.0.1...bc-radiance-2060.0.2) (2026-12-07)


### Fixes

* **radiance:** rad0100 DFlash2 fold at head_dim 128 only where a fused row serves the KV dtype ([#2357](https://github.com/audiagentic/bigcherry/issues/2357)) ([ad64213](https://github.com/audiagentic/bigcherry/commit/ad64213bf42b9d5dace3f4a5e5ea0cf67d550781))

## [2060.0.1](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2060.0.0...bc-radiance-2060.0.1) (2026-12-07)


### Fixes

* **radiance:** rad0098 explicit cards or rank list exempt from the 2.6.0 one-architecture TP rule (serving-core) ([#2353](https://github.com/audiagentic/bigcherry/issues/2353)) ([7222d89](https://github.com/audiagentic/bigcherry/commit/7222d8993a41df88cd6757f453a1f03f3209c72d))

## [2060.0.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2050.8.1...bc-radiance-2060.0.0) (2026-12-07)


### New and changed

* **radiance:** bump the pin to Radiance 2.6.0 ([#2335](https://github.com/audiagentic/bigcherry/issues/2335)) ([5e93ab2](https://github.com/audiagentic/bigcherry/commit/5e93ab2df244a89e14c250205ce45884e3f5ce8c))

## [2050.8.1](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2050.8.0...bc-radiance-2050.8.1) (2026-12-07)


### Fixes

* **radiance:** release config list, kernel order and row-count tests ([#2340](https://github.com/audiagentic/bigcherry/issues/2340)) ([250e888](https://github.com/audiagentic/bigcherry/commit/250e8888d013475c64e185581eb8ff0fedce8c89))

## [2050.8.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2050.7.0...bc-radiance-2050.8.0) (2026-12-07)


### New and changed

* **radiance:** hc_read row for gfx1100 in libr3d-bc, no register spills ([#2334](https://github.com/audiagentic/bigcherry/issues/2334)) ([c05fc41](https://github.com/audiagentic/bigcherry/commit/c05fc412812bbd89b1604a13ef77ffc70a78f40c))

## [2050.7.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2050.6.0...bc-radiance-2050.7.0) (2026-12-06)


### New and changed

* **radiance:** the release carries upstream libr3d, built unchanged (RUM34) ([#2306](https://github.com/audiagentic/bigcherry/issues/2306)) ([833f7c1](https://github.com/audiagentic/bigcherry/commit/833f7c1bfc9c8f078a94b7c58a888f86d1be1f6e))

## [2050.6.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2050.5.0...bc-radiance-2050.6.0) (2026-12-06)


### New and changed

* **radiance:** register gfx1100 Hadamard FP8 row ([#2298](https://github.com/audiagentic/bigcherry/issues/2298)) ([6d30d37](https://github.com/audiagentic/bigcherry/commit/6d30d374c7838cc8b6940a6e5be7e6e9b8e0df68))

## [2050.5.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2050.4.0...bc-radiance-2050.5.0) (2026-12-06)


### New and changed

* **radiance:** register wide IQ8R tiled libr3d-bc row ([#2293](https://github.com/audiagentic/bigcherry/issues/2293)) ([ade7257](https://github.com/audiagentic/bigcherry/commit/ade7257b44ac6de6c8815d9358d8091f7aad6135))

## [2050.4.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2050.3.0...bc-radiance-2050.4.0) (2026-12-06)


### New and changed

* **radiance:** libr2d-bc, the rotated FP8 activation quantiser row for gfx1030 (RUM32) ([#2283](https://github.com/audiagentic/bigcherry/issues/2283)) ([05658f2](https://github.com/audiagentic/bigcherry/commit/05658f2b15983df77859d2583adac7ebe38dc557))

## [2050.3.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2050.2.0...bc-radiance-2050.3.0) (2026-12-06)


### New and changed

* **radiance:** scaffold the libr3d-bc IQ8R plugin (RUM32) ([#2284](https://github.com/audiagentic/bigcherry/issues/2284)) ([1aaf611](https://github.com/audiagentic/bigcherry/commit/1aaf61191c2badfa6249dcb55f2b399c2575946e))

## [2050.2.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2050.1.0...bc-radiance-2050.2.0) (2026-12-06)


### New and changed

* **radiance:** run the W4 many-row forms as a libr2 moe_gemm_q row ([#2276](https://github.com/audiagentic/bigcherry/issues/2276)) ([b7be5d1](https://github.com/audiagentic/bigcherry/commit/b7be5d17d3050405655f7a8a881d2fdc648d5e41))

## [2050.1.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2050.0.0...bc-radiance-2050.1.0) (2026-12-06)


### New and changed

* **radiance:** libr4d-bc, an override library built from upstream source (RUM32) ([#2270](https://github.com/audiagentic/bigcherry/issues/2270)) ([f0a9aab](https://github.com/audiagentic/bigcherry/commit/f0a9aab0c10ae149c94bab80d1c880fdb2e62ebe))

## [2050.0.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2041.21.0...bc-radiance-2050.0.0) (2026-12-05)


### New and changed

* **radiance:** serve on Radiance 2.5.0 ([#2246](https://github.com/audiagentic/bigcherry/issues/2246)) ([592a43f](https://github.com/audiagentic/bigcherry/commit/592a43fe447493b5123827d32f8497356ed07764))

## [2041.21.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2041.20.0...bc-radiance-2041.21.0) (2026-12-05)


### New and changed

* **radiance:** expert helpers run IQ2 and IQ8R on the engine's blocks with an 8-byte route record ([#2235](https://github.com/audiagentic/bigcherry/issues/2235)) ([447360d](https://github.com/audiagentic/bigcherry/commit/447360d2c023079f675e7bea56eeea93aab0a5b1))

## [2041.20.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2041.19.4...bc-radiance-2041.20.0) (2026-12-04)


### New and changed

* **radiance:** run IQ8R expert helpers on the native executor ([#2228](https://github.com/audiagentic/bigcherry/issues/2228)) ([f875df6](https://github.com/audiagentic/bigcherry/commit/f875df68b52d065ff708d5ebb3f0a8431f484365))

## [2041.19.4](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2041.19.3...bc-radiance-2041.19.4) (2026-12-04)


### Fixes

* **serving:** drop MemFree admission floor ([#2218](https://github.com/audiagentic/bigcherry/issues/2218)) ([3f8a52c](https://github.com/audiagentic/bigcherry/commit/3f8a52c2c7ce9f2be8d7831418f8730a8d5c8759))

## [2041.19.3](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2041.19.2...bc-radiance-2041.19.3) (2026-12-04)


### Fixes

* **serving:** admit fractional reserve in sealed inspector reports ([#2215](https://github.com/audiagentic/bigcherry/issues/2215)) ([d6f47b8](https://github.com/audiagentic/bigcherry/commit/d6f47b86e8943568cf8d7069e70e2f3dea70c45d))

## [2041.19.2](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2041.19.1...bc-radiance-2041.19.2) (2026-12-04)


### Fixes

* **radiance:** remove the F3 sidecar wiring from the remote-MoE production path ([#2212](https://github.com/audiagentic/bigcherry/issues/2212)) ([58ac80a](https://github.com/audiagentic/bigcherry/commit/58ac80a75d4993d09ca5451c4b57df4d6c0dd3c0))

## [2041.19.1](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2041.19.0...bc-radiance-2041.19.1) (2026-12-04)


### Fixes

* **radiance:** reapply missing Qwen4 review contracts ([#2209](https://github.com/audiagentic/bigcherry/issues/2209)) ([f9857e1](https://github.com/audiagentic/bigcherry/commit/f9857e12399c2d40fc8826d8fc4b98ae9c7d5ec9))

## [2041.19.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2041.18.0...bc-radiance-2041.19.0) (2026-12-04)


### New and changed

* **radiance:** integrate experimental Qwen4 native INT8 qualification ([#2197](https://github.com/audiagentic/bigcherry/issues/2197)) ([25092f3](https://github.com/audiagentic/bigcherry/commit/25092f3f9e93f49c75b3b11aa81c0e219ba1db4f))

## [2041.18.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2041.17.1...bc-radiance-2041.18.0) (2026-12-04)


### New and changed

* **radiance:** engine snapshot and publication binding for the F3 route sidecar ([#2200](https://github.com/audiagentic/bigcherry/issues/2200)) ([82e52c6](https://github.com/audiagentic/bigcherry/commit/82e52c62519effbfa40854db9acbee65fe6892c6))

## [2041.17.1](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2041.17.0...bc-radiance-2041.17.1) (2026-12-04)


### Fixes

* **radiance:** bound the experimental F2s gather launch by the output view ([#2195](https://github.com/audiagentic/bigcherry/issues/2195)) ([8e9eb63](https://github.com/audiagentic/bigcherry/commit/8e9eb632bc7f64e7229aa87e406c7ffc4677bdd5))

## [2041.17.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2041.16.0...bc-radiance-2041.17.0) (2026-12-04)


### New and changed

* **radiance:** bounded ownership and failure latch for the F3 route sidecar ([#2194](https://github.com/audiagentic/bigcherry/issues/2194)) ([ca05bd5](https://github.com/audiagentic/bigcherry/commit/ca05bd532d3bc688e89540466292fcf7faa0f9c9))


### Fixes

* **radiance:** validate complete remote expert admission ([#2193](https://github.com/audiagentic/bigcherry/issues/2193)) ([bfa27a0](https://github.com/audiagentic/bigcherry/commit/bfa27a00c77e85742c230e15c4bbd293088d99f2))

## [2041.16.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2041.15.1...bc-radiance-2041.16.0) (2026-12-04)


### New and changed

* **radiance:** expected-route sidecar for F3 route completeness, host slice ([#2189](https://github.com/audiagentic/bigcherry/issues/2189)) ([b59f43d](https://github.com/audiagentic/bigcherry/commit/b59f43d66446979c639d0895d60778bd6b1045e4))

## [2041.15.1](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2041.15.0...bc-radiance-2041.15.1) (2026-12-03)


### Fixes

* **serving:** accept the Radiance i8 KV cache ([#2169](https://github.com/audiagentic/bigcherry/issues/2169)) ([8082854](https://github.com/audiagentic/bigcherry/commit/8082854b19afdd450811520939018839384edff2))

## [2041.15.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2041.14.1...bc-radiance-2041.15.0) (2026-12-03)


### New and changed

* **lab:** add opt-in H13 native fixture bridge ([#2164](https://github.com/audiagentic/bigcherry/issues/2164)) ([b46a6c6](https://github.com/audiagentic/bigcherry/commit/b46a6c6ebeb0d53abf158f2d42b083616852b376))

## [2041.14.1](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2041.14.0...bc-radiance-2041.14.1) (2026-12-03)


### Fixes

* **lab:** derive replay geometry and register fixed-cell documentation ([#2143](https://github.com/audiagentic/bigcherry/issues/2143)) ([dfe0b3c](https://github.com/audiagentic/bigcherry/commit/dfe0b3c351d1970a03ccd0a6890022ae9b2b61fb))

## [2041.14.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2041.13.0...bc-radiance-2041.14.0) (2026-12-03)


### New and changed

* **radiance:** experimental stream keepalive patch rad0095 for long prefills ([#2129](https://github.com/audiagentic/bigcherry/issues/2129)) ([ebd0e07](https://github.com/audiagentic/bigcherry/commit/ebd0e07f43f46289474d03709d986350cd835e47))

## [2041.13.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2041.12.0...bc-radiance-2041.13.0) (2026-12-03)


### New and changed

* **libr2:** W4 prefill rows host contract and boundary matrix ([#2119](https://github.com/audiagentic/bigcherry/issues/2119)) ([00889e0](https://github.com/audiagentic/bigcherry/commit/00889e04a13431332e31bad6fbe7e5d5030c35df))

## [2041.12.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2041.11.1...bc-radiance-2041.12.0) (2026-12-03)


### New and changed

* **serving:** host-kv-mib expressions, system reserve, auto as 1.5x the VRAM KV cache within the free room ([#2118](https://github.com/audiagentic/bigcherry/issues/2118)) ([e192c88](https://github.com/audiagentic/bigcherry/commit/e192c8857d5ca7c3d3f615aea315be28b456ce18))

## [2041.11.1](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2041.11.0...bc-radiance-2041.11.1) (2026-12-03)


### Fixes

* **serving:** host-kv-mib auto sizes from host room; drop pool-plus-one threshold ([#2112](https://github.com/audiagentic/bigcherry/issues/2112)) ([12e0d74](https://github.com/audiagentic/bigcherry/commit/12e0d7416a431db9ebf4f4ef00b065855ee2f44c))

## [2041.11.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2041.10.0...bc-radiance-2041.11.0) (2026-12-02)


### New and changed

* **patch:** rad0094 experimental native IQ8R quantised routed-expert host test (F1C cell 1) ([#2104](https://github.com/audiagentic/bigcherry/issues/2104)) ([ba63cfe](https://github.com/audiagentic/bigcherry/commit/ba63cfe773742bc689fadc795160195465b70f12))

## [2041.10.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2041.9.1...bc-radiance-2041.10.0) (2026-12-02)


### New and changed

* **patch:** rad0093 experimental device spike test that preserves the M=129 regression ([#2098](https://github.com/audiagentic/bigcherry/issues/2098)) ([f9ca1f1](https://github.com/audiagentic/bigcherry/commit/f9ca1f174c0c2c55c92956f1ae570a7b4d95bb7b))

## [2041.9.1](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2041.9.0...bc-radiance-2041.9.1) (2026-12-02)


### Fixes

* **libr3:** read the ggml declaration block so gfx11 ggml rows are compiled in ([#2084](https://github.com/audiagentic/bigcherry/issues/2084)) ([535d246](https://github.com/audiagentic/bigcherry/commit/535d2463aa83b6db982d2dca8b5362fbeb5a62c9))

## [2041.9.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2041.8.0...bc-radiance-2041.9.0) (2026-12-02)


### New and changed

* **lab:** ggml-row-check, the correctness gate for the gfx11 ggml rows ([#2085](https://github.com/audiagentic/bigcherry/issues/2085)) ([000472a](https://github.com/audiagentic/bigcherry/commit/000472ad33459fe73feb525743f7b2d7ac88c679))

## [2041.8.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2041.7.0...bc-radiance-2041.8.0) (2026-12-02)


### New and changed

* **patch:** rad0092 experimental selected-load seam for the native loader (RUM14 F2) ([#2079](https://github.com/audiagentic/bigcherry/issues/2079)) ([d7b57d9](https://github.com/audiagentic/bigcherry/commit/d7b57d9ce62e1fdd91d941b099a8650edd09bd5b))

## [2041.7.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2041.6.1...bc-radiance-2041.7.0) (2026-12-02)


### New and changed

* **patch:** rad0091 experimental native BF16 routed-expert host test for RUM19 F1 ([#2075](https://github.com/audiagentic/bigcherry/issues/2075)) ([6afa270](https://github.com/audiagentic/bigcherry/commit/6afa270cac158b0c01cbacc7cd0bf08339d666ca))

## [2041.6.1](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2041.6.0...bc-radiance-2041.6.1) (2026-12-02)


### Fixes

* **power:** the R9700 efficient setting applies no voltage offset ([#2071](https://github.com/audiagentic/bigcherry/issues/2071)) ([fa62ee7](https://github.com/audiagentic/bigcherry/commit/fa62ee76ac47e8b796a151e3794df9075c7417a7))

## [2041.6.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2041.5.0...bc-radiance-2041.6.0) (2026-12-02)


### New and changed

* **radiance:** the measured Qwen3.8-27B configs turn the host RAM KV tier on (auto, overlap) with early publication ([#2064](https://github.com/audiagentic/bigcherry/issues/2064)) ([ecc81ec](https://github.com/audiagentic/bigcherry/commit/ecc81ec4f28eee378eba2adbefe6ef1b94ccf512))

## [2041.5.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2041.4.0...bc-radiance-2041.5.0) (2026-12-02)


### New and changed

* **patch:** promote rad0083_prefix_early_publish ([#2059](https://github.com/audiagentic/bigcherry/issues/2059)) ([b4178bd](https://github.com/audiagentic/bigcherry/commit/b4178bd9a96598c02f646283cd027d446b65099c))

## [2041.4.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2041.3.0...bc-radiance-2041.4.0) (2026-12-02)


### New and changed

* **patch:** promote rad0076_tier_kernels_per_rank, rad0078_sessions_fresh, rad0079_tier_rebind_lost, rad0080_tier_host_tokens, rad0081_tier_verify, rad0082_kv_cache_method ([#2055](https://github.com/audiagentic/bigcherry/issues/2055)) ([d594dfd](https://github.com/audiagentic/bigcherry/commit/d594dfdd4cb4d5aee40abde577d78714381c1c87))

## [2041.3.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2041.2.2...bc-radiance-2041.3.0) (2026-12-01)


### New and changed

* **serving:** capture the recorder snapshot before the engine stops (MRC09 S2) ([#2028](https://github.com/audiagentic/bigcherry/issues/2028)) ([f13cb55](https://github.com/audiagentic/bigcherry/commit/f13cb55c5a84c00f7974d3e732bbcab9d6653192))

## [2041.2.2](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2041.2.1...bc-radiance-2041.2.2) (2026-12-01)


### Fixes

* **serving:** judge a heat file's date against the time it was read, not the time the check began ([#2022](https://github.com/audiagentic/bigcherry/issues/2022)) ([bc91f6e](https://github.com/audiagentic/bigcherry/commit/bc91f6eeb87ee5db3c9cec839a0c23070032a801))

## [2041.2.1](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2041.2.0...bc-radiance-2041.2.1) (2026-12-01)


### Fixes

* **radiance:** overlap gives up a surplus host copy only for a copy the front needs ([#2015](https://github.com/audiagentic/bigcherry/issues/2015)) ([e8b50da](https://github.com/audiagentic/bigcherry/commit/e8b50da5dcfdf68694d3cabdb3d2d39dc7d7f1bb))

## [2041.2.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2041.1.0...bc-radiance-2041.2.0) (2026-12-01)


### New and changed

* **radiance:** keep the drafter window in checkpoint slots on the 27B configs ([#2009](https://github.com/audiagentic/bigcherry/issues/2009)) ([c83ee60](https://github.com/audiagentic/bigcherry/commit/c83ee60672da484b07d28109d0bc776b971fbeef))

## [2041.1.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2041.0.0...bc-radiance-2041.1.0) (2026-11-30)


### New and changed

* **serving:** host KV tier auto takes only the free amdgpu pin cap and names the limit (RSC26) ([f5845c1](https://github.com/audiagentic/bigcherry/commit/f5845c184e4d688e5734f9acec6081dbc07dc754))
* **serving:** host KV tier plan record, opt-in auto sizing and restore verify setting (RSC26) ([03d3d0e](https://github.com/audiagentic/bigcherry/commit/03d3d0e7ff6cd48a2bfe437995c7351c5c0e7eb9))


### Fixes

* **serving:** kv-tier-verify defaults to off, so an engine without the check can still run a tier (RSC26) ([ba74919](https://github.com/audiagentic/bigcherry/commit/ba74919c3a6c5617f5d497cea2059990f0254b8a))

## [2041.0.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2031.8.1...bc-radiance-2041.0.0) (2026-11-30)


### Fixes

* **release:** pin-bump pins the commit for engines that state their version beside the pin ([66fa690](https://github.com/audiagentic/bigcherry/commit/66fa690ec4f72472ddf011e61ac48decf52dfc4d))

## [2031.8.1](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2031.8.0...bc-radiance-2031.8.1) (2026-11-30)


### Fixes

* **serving:** explain reads the verified bundle's configs when none are named, as start does ([#1987](https://github.com/audiagentic/bigcherry/issues/1987)) ([1b3eeeb](https://github.com/audiagentic/bigcherry/commit/1b3eeebd3de831e5c9ab6dd3d14d371059e2853d))

## [2031.8.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2031.7.0...bc-radiance-2031.8.0) (2026-11-30)


### New and changed

* **serving:** bc-serve init writes an editable config for this host's cards from the shipped configs ([#1984](https://github.com/audiagentic/bigcherry/issues/1984)) ([b4e8580](https://github.com/audiagentic/bigcherry/commit/b4e858010a80f5952a211635b7529a7362069260))

## [2031.7.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2031.6.0...bc-radiance-2031.7.0) (2026-11-30)


### New and changed

* **radiance:** rad0081 kv-tier-verify checks host-tier entries before a restore ([#1973](https://github.com/audiagentic/bigcherry/issues/1973)) ([f2a4ecd](https://github.com/audiagentic/bigcherry/commit/f2a4ecddfaa7eb7e83beb786fbe58c36989f1990))

## [2031.6.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2031.5.0...bc-radiance-2031.6.0) (2026-11-30)


### New and changed

* **serving:** a host's work root can override the release's data files; docs ([#1970](https://github.com/audiagentic/bigcherry/issues/1970)) ([23172c1](https://github.com/audiagentic/bigcherry/commit/23172c16dbc09835d912f2a2e5845b70f406cfe1))

## [2031.5.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2031.4.0...bc-radiance-2031.5.0) (2026-11-30)


### New and changed

* **serving:** per-card power settings are a devices section of power-profiles.yaml; power-site.yaml goes ([#1966](https://github.com/audiagentic/bigcherry/issues/1966)) ([e977ee7](https://github.com/audiagentic/bigcherry/commit/e977ee7ffca390e00dd673f5d46bdbea0ef638bb))

## [2031.4.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2031.3.1...bc-radiance-2031.4.0) (2026-11-30)


### New and changed

* **serving:** read helper settings from the release's data/helper_profile.yaml at run time ([#1964](https://github.com/audiagentic/bigcherry/issues/1964)) ([1727516](https://github.com/audiagentic/bigcherry/commit/172751673a6d5c0e49ebd0b20aae3037a6a05bd8))

## [2031.3.1](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2031.3.0...bc-radiance-2031.3.1) (2026-11-30)


### Fixes

* **radiance:** efficient caps the XTX at 2500 MHz, from a 27B power matrix ([#1960](https://github.com/audiagentic/bigcherry/issues/1960)) ([111daf0](https://github.com/audiagentic/bigcherry/commit/111daf024f2141b56aa2b506c97f4cdd9c8b7d02))

## [2031.3.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2031.2.2...bc-radiance-2031.3.0) (2026-11-30)


### New and changed

* **serving:** drop power qualification receipts (PWR18) ([#1955](https://github.com/audiagentic/bigcherry/issues/1955)) ([16d50b0](https://github.com/audiagentic/bigcherry/commit/16d50b074b02529e8d5f6e9ff03608656e5f0f77))

## [2031.2.2](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2031.2.1...bc-radiance-2031.2.2) (2026-11-30)


### Fixes

* **radiance:** the R9700 efficient setting is -100 mV; evidence of the -125 mV hang; plan PWR18 ([#1953](https://github.com/audiagentic/bigcherry/issues/1953)) ([c869aa3](https://github.com/audiagentic/bigcherry/commit/c869aa37183eb46c5e3406d5ab68ba4996ae61dc))
* **serving:** resend a power restore whose OverDrive commit the firmware refuses for a moment ([#1952](https://github.com/audiagentic/bigcherry/issues/1952)) ([0ed2df0](https://github.com/audiagentic/bigcherry/commit/0ed2df0c59701fd14cf22463eee84a471190ece9))

## [2031.2.1](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2031.2.0...bc-radiance-2031.2.1) (2026-11-30)


### Fixes

* **serving:** route the power settle wait through the sealed backend interface ([#1948](https://github.com/audiagentic/bigcherry/issues/1948)) ([27458c1](https://github.com/audiagentic/bigcherry/commit/27458c1c5df0de2e40b171a48c1e2c2605d74457))

## [2031.2.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2031.1.1...bc-radiance-2031.2.0) (2026-11-30)


### New and changed

* **serving:** calibration seeds read at run time from the release's data/calibration.yaml ([#1932](https://github.com/audiagentic/bigcherry/issues/1932)) ([715b667](https://github.com/audiagentic/bigcherry/commit/715b66728a8739c2555178a9466311883b51b0ac))

## [2031.1.1](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2031.1.0...bc-radiance-2031.1.1) (2026-11-30)


### Fixes

* **serving:** an unresolved power journal does not block a start that writes nothing ([#1927](https://github.com/audiagentic/bigcherry/issues/1927)) ([2c3a12a](https://github.com/audiagentic/bigcherry/commit/2c3a12ad9c81c7077654a8583ef62c4f55464c5f))
* **serving:** wait for a faulted card's controls to read back before refusing a power restore ([#1935](https://github.com/audiagentic/bigcherry/issues/1935)) ([315c8c6](https://github.com/audiagentic/bigcherry/commit/315c8c6eb635a4c818e04582371fcb5a531f8705))

## [2031.1.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2031.0.1...bc-radiance-2031.1.0) (2026-11-30)


### New and changed

* **serving:** read card types from a shipped YAML file at run time ([#1905](https://github.com/audiagentic/bigcherry/issues/1905)) ([38ee526](https://github.com/audiagentic/bigcherry/commit/38ee5263f104ae9c9e7481edce26bf72a805a8ec))


### Fixes

* **radiance:** accept the published 2031 line until the pin reaches it; drop the duplicate changelog entry ([#1919](https://github.com/audiagentic/bigcherry/issues/1919)) ([e5950dc](https://github.com/audiagentic/bigcherry/commit/e5950dc25ec67b5379078a388ecab9e651ba485c))

## [2031.0.1](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2031.0.0...bc-radiance-2031.0.1) (2026-11-30)


### Fixes

* **radiance:** shipped configs map the reasoning effort high and max to Qwen3.8's xhigh ([#1910](https://github.com/audiagentic/bigcherry/issues/1910)) ([b1cfdcc](https://github.com/audiagentic/bigcherry/commit/b1cfdccafb64647933ec542cf154960fd48e6714))

## [2031.0.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2030.12.4...bc-radiance-2031.0.0) (2026-11-30)


### ⚠ BREAKING CHANGES

* **serving:** external power profiles with a default, no platform lease in bc-serve ([#1896](https://github.com/audiagentic/bigcherry/issues/1896))

### New and changed

* **serving:** external power profiles with a default, no platform lease in bc-serve ([#1896](https://github.com/audiagentic/bigcherry/issues/1896)) ([58285c6](https://github.com/audiagentic/bigcherry/commit/58285c6c951cf25c8663e78d43daf81fd79c0917))

## [2030.12.4](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2030.12.3...bc-radiance-2030.12.4) (2026-11-29)


### Fixes

* **radiance:** refuse a zero original board cap in the power preflight ([#1889](https://github.com/audiagentic/bigcherry/issues/1889)) ([0a0bef6](https://github.com/audiagentic/bigcherry/commit/0a0bef6c048296690be6393a224f2aa827a652cb))

## [2030.12.3](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2030.12.2...bc-radiance-2030.12.3) (2026-11-29)


### Fixes

* **radiance:** key stored startup measurements by what shapes them and measure again in the same start ([#1883](https://github.com/audiagentic/bigcherry/issues/1883)) ([1e02ba7](https://github.com/audiagentic/bigcherry/commit/1e02ba7d277a104d34164fa23251806931933a16))

## [2030.12.2](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2030.12.1...bc-radiance-2030.12.2) (2026-11-29)


### Fixes

* **radiance:** find the live-placement calibration by model and cards only ([#1877](https://github.com/audiagentic/bigcherry/issues/1877)) ([fe4bce7](https://github.com/audiagentic/bigcherry/commit/fe4bce7ce57de7ebaf4bd20559706d54fd7bc13e))

## [2030.12.1](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2030.12.0...bc-radiance-2030.12.1) (2026-11-29)


### Fixes

* **radiance:** keep a power qualification across kernel and driver upgrades ([#1878](https://github.com/audiagentic/bigcherry/issues/1878)) ([6c06180](https://github.com/audiagentic/bigcherry/commit/6c061807fe2c297fce1332be03436648177ecd2e))

## [2030.12.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2030.11.1...bc-radiance-2030.12.0) (2026-11-29)


### New and changed

* **radiance:** efficient power profile applies by default at model start ([#1768](https://github.com/audiagentic/bigcherry/issues/1768)) ([babd51a](https://github.com/audiagentic/bigcherry/commit/babd51aa0f4456247f51f102d13ba7b7ec681017))

## [2030.11.1](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2030.11.0...bc-radiance-2030.11.1) (2026-11-29)


### Fixes

* **serving:** read helper logs incrementally and check native config variants ([#1839](https://github.com/audiagentic/bigcherry/issues/1839)) ([710fb63](https://github.com/audiagentic/bigcherry/commit/710fb63f3a16e1c7a013e575d8fbe93a5fa7bc7a))

## [2030.11.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2030.10.0...bc-radiance-2030.11.0) (2026-11-29)


### New and changed

* **radiance:** bc-serve's KV cache fallback is the bf16_i8 standard ([#1836](https://github.com/audiagentic/bigcherry/issues/1836)) ([e0eef55](https://github.com/audiagentic/bigcherry/commit/e0eef55454fa9d18f305fbb9960f803543cf7d77))
* **radiance:** bf16_i8 is the standard KV cache for the Qwen3.8-27B configs ([#1835](https://github.com/audiagentic/bigcherry/issues/1835)) ([cda7813](https://github.com/audiagentic/bigcherry/commit/cda7813cf93c0a9d6d438944d5ed5f56e9d7c031))

## [2030.10.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2030.9.0...bc-radiance-2030.10.0) (2026-11-29)


### New and changed

* **patch:** promote rad0073_growth_error_status ([#1829](https://github.com/audiagentic/bigcherry/issues/1829)) ([a9df697](https://github.com/audiagentic/bigcherry/commit/a9df697943726008c336a6aeeab8819f3576bbea))

## [2030.9.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2030.8.2...bc-radiance-2030.9.0) (2026-11-28)


### New and changed

* **patch:** promote rad0074_session_beyond_pool ([#1822](https://github.com/audiagentic/bigcherry/issues/1822)) ([5b63454](https://github.com/audiagentic/bigcherry/commit/5b63454585fb32e0329030d3ee732a49c3f292cf))

## [2030.8.2](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2030.8.1...bc-radiance-2030.8.2) (2026-11-28)


### Fixes

* **rsc17:** start with a --max-model-len larger than the KV cache and report its capacity ([#1817](https://github.com/audiagentic/bigcherry/issues/1817)) ([ac44cca](https://github.com/audiagentic/bigcherry/commit/ac44cca3a99c092965dbde520a7fe871e215df9e))

## [2030.8.1](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2030.8.0...bc-radiance-2030.8.1) (2026-11-28)


### Fixes

* **radiance:** count queue scratch and prefetch in each rank's memory ledger (RSC17) ([#1808](https://github.com/audiagentic/bigcherry/issues/1808)) ([47185b2](https://github.com/audiagentic/bigcherry/commit/47185b250a088fe04675ddbf7949821ea1c455fe))

## [2030.8.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2030.7.0...bc-radiance-2030.8.0) (2026-11-28)


### New and changed

* **radiance:** qwen27b-tp3-long-q4bc config for the three-rank IQ4R-L V4 container ([#1801](https://github.com/audiagentic/bigcherry/issues/1801)) ([a9984d6](https://github.com/audiagentic/bigcherry/commit/a9984d6f514720f22422645075a710748ffbfbd1))

## [2030.7.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2030.6.1...bc-radiance-2030.7.0) (2026-11-28)


### New and changed

* **radiance:** qwen27b-tp3-long-q6 config for the upstream IQ6R-L V4 container ([#1796](https://github.com/audiagentic/bigcherry/issues/1796)) ([da5a420](https://github.com/audiagentic/bigcherry/commit/da5a420463533badd0786c5bd2f13a8d06a83b54))


### Performance

* **bc-iqr:** the vocabulary head skips blocks of padding rows ([#1797](https://github.com/audiagentic/bigcherry/issues/1797)) ([210fddb](https://github.com/audiagentic/bigcherry/commit/210fddb3d12e5ec7bc682e7081c253636de6b24a))

## [2030.6.1](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2030.6.0...bc-radiance-2030.6.1) (2026-11-28)


### Fixes

* **release:** a config rename no longer blocks upgrading an installed release ([#1792](https://github.com/audiagentic/bigcherry/issues/1792)) ([a1e8c49](https://github.com/audiagentic/bigcherry/commit/a1e8c499718b0c0a4856fa769279c1991aec3d58))

## [2030.6.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2030.5.2...bc-radiance-2030.6.0) (2026-11-28)


### New and changed

* **radiance:** name the weight width in the Qwen 27B TP3 config names ([#1787](https://github.com/audiagentic/bigcherry/issues/1787)) ([0cf55e3](https://github.com/audiagentic/bigcherry/commit/0cf55e3ffe3c9a9e87b6dd04c9eab42a6a05d50c))

## [2030.5.2](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2030.5.1...bc-radiance-2030.5.2) (2026-11-28)


### Fixes

* **radiance:** bc-iqr's 6-bit gated tile runs the native gfx1100 path ([#1780](https://github.com/audiagentic/bigcherry/issues/1780)) ([a60d0fb](https://github.com/audiagentic/bigcherry/commit/a60d0fb7c2c45f7f00ed46054298c0164ed6d9d6))

## [2030.5.1](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2030.5.0...bc-radiance-2030.5.1) (2026-11-28)


### Fixes

* **serving:** the runtime MTP guard exempts a native profile-ops start ([#1778](https://github.com/audiagentic/bigcherry/issues/1778)) ([daa11e0](https://github.com/audiagentic/bigcherry/commit/daa11e0be0191738e4fe614f72c7e8a75497924e))

## [2030.5.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2030.4.0...bc-radiance-2030.5.0) (2026-11-28)


### New and changed

* **radiance:** IQR-V4 TP3 long config with a bf16-key, int8-value cache ([#1767](https://github.com/audiagentic/bigcherry/issues/1767)) ([20421c6](https://github.com/audiagentic/bigcherry/commit/20421c673975f4976988595b2aef3403de1fecdd))

## [2030.4.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2030.3.0...bc-radiance-2030.4.0) (2026-11-28)


### New and changed

* **unit-harness:** Flash-Next expert GEMM family (moe_gemm_w4a8i8) ([#1760](https://github.com/audiagentic/bigcherry/issues/1760)) ([32bfa64](https://github.com/audiagentic/bigcherry/commit/32bfa64cce8341bda1b89e4dfee046bdeb008f44))

## [2030.3.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2030.2.0...bc-radiance-2030.3.0) (2026-11-28)


### New and changed

* **unit-harness:** int8 trunk family for Flash-Next's engine rows ([#1757](https://github.com/audiagentic/bigcherry/issues/1757)) ([c7de26e](https://github.com/audiagentic/bigcherry/commit/c7de26e924fe144fe135fce6a27cf6d86f8bc29e))

## [2030.2.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2030.1.1...bc-radiance-2030.2.0) (2026-11-28)


### New and changed

* **unit-harness:** int8 vocabulary head family; families name every row their case checks ([#1751](https://github.com/audiagentic/bigcherry/issues/1751)) ([ba0da4d](https://github.com/audiagentic/bigcherry/commit/ba0da4dee61c6a87606885fe102d747ffa496d4a))

## [2030.1.1](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2030.1.0...bc-radiance-2030.1.1) (2026-11-28)


### Performance

* **radiance:** qwen27b TP2 and TP3 batch 4096, TP2 pipelined prefill (VTP59) ([#1747](https://github.com/audiagentic/bigcherry/issues/1747)) ([fef265b](https://github.com/audiagentic/bigcherry/commit/fef265bec534c9d1a5c2e82ed77adef84814da83))

## [2030.1.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2030.0.0...bc-radiance-2030.1.0) (2026-11-28)


### New and changed

* **unit-harness:** IQ8R trunk family on the 2.3.0 pin; replay only changed kernel code ([#1743](https://github.com/audiagentic/bigcherry/issues/1743)) ([04cffc8](https://github.com/audiagentic/bigcherry/commit/04cffc8681dd1e6f3600e8a2cddef72a790473a5))

## [2030.0.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2020.24.1...bc-radiance-2030.0.0) (2026-11-28)


### Fixes

* **radiance:** build on upstream Radiance 2.3.0; source descriptions follow the pin ([9cd7264](https://github.com/audiagentic/bigcherry/commit/9cd72640e0467dc5eda4e8dd4e7779fcb2614e5c))

## [2020.24.1](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2020.24.0...bc-radiance-2020.24.1) (2026-11-27)


### Fixes

* **serving:** join the heat-test helper threads before asserting ([#1729](https://github.com/audiagentic/bigcherry/issues/1729)) ([ff1796b](https://github.com/audiagentic/bigcherry/commit/ff1796b228b52edbc40587f74eb86ec16b39bf48))

## [2020.24.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2020.23.2...bc-radiance-2020.24.0) (2026-11-27)


### New and changed

* **labs:** land IQ6R-V4 converter toolchain, rad0062 patch and lane evidence ([#1718](https://github.com/audiagentic/bigcherry/issues/1718)) ([f818ec5](https://github.com/audiagentic/bigcherry/commit/f818ec5dac6db40eb5d3d7f23be1025d43409d93))

## [2020.23.2](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2020.23.1...bc-radiance-2020.23.2) (2026-11-27)


### Fixes

* **power:** fence same-lease power owners and align qualification captures ([#1704](https://github.com/audiagentic/bigcherry/issues/1704)) ([c7c1edb](https://github.com/audiagentic/bigcherry/commit/c7c1edbd5d84b6da0a18a979ce94397b367fd210))
* **power:** freeze stock and efficient profile intent ([#1707](https://github.com/audiagentic/bigcherry/issues/1707)) ([404a586](https://github.com/audiagentic/bigcherry/commit/404a586749f12c722906a05c236fa4a515da0b4f))
* **power:** harden native recovery and reciprocal journal admission ([#1701](https://github.com/audiagentic/bigcherry/issues/1701)) ([2b283d8](https://github.com/audiagentic/bigcherry/commit/2b283d8655a477a52165689737f3cc57ca297364))
* **radiance:** select efficient power intent for shipped models ([#1708](https://github.com/audiagentic/bigcherry/issues/1708)) ([677dc54](https://github.com/audiagentic/bigcherry/commit/677dc54a67d2b92bac3e245541dbb3d7cbd67762))

## [2020.23.1](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2020.23.0...bc-radiance-2020.23.1) (2026-11-26)


### Fixes

* **power:** implement reversible RDNA4 shader offsets in both owners ([#1685](https://github.com/audiagentic/bigcherry/issues/1685)) ([4eabbd6](https://github.com/audiagentic/bigcherry/commit/4eabbd6c784a14df10e4433388d8dff6f199cad2))

## [2020.23.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2020.22.0...bc-radiance-2020.23.0) (2026-11-26)


### New and changed

* **radiance:** bind native qualification scope and physical evidence ([#1670](https://github.com/audiagentic/bigcherry/issues/1670)) ([2b75a81](https://github.com/audiagentic/bigcherry/commit/2b75a81cedd11beb8e99e1f11456d0b4ec5ca035))


### Fixes

* **rsc02:** a KL run's managed start scores the trunk: speculative depth 0 ([#1675](https://github.com/audiagentic/bigcherry/issues/1675)) ([6d576a7](https://github.com/audiagentic/bigcherry/commit/6d576a724dfe958eeb5d342ef271fafe57611f69))

## [2020.22.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2020.21.1...bc-radiance-2020.22.0) (2026-11-26)


### New and changed

* **radiance:** resolve kernel qualification from build groups ([#1644](https://github.com/audiagentic/bigcherry/issues/1644)) ([f29a806](https://github.com/audiagentic/bigcherry/commit/f29a806e86c646b88bdf3fb14ca804399e097908))


### Fixes

* **rsc14:** a plan mismatch the host cannot hold is a room refusal (exit 4), not drift ([#1668](https://github.com/audiagentic/bigcherry/issues/1668)) ([6b53745](https://github.com/audiagentic/bigcherry/commit/6b53745fcc0ff834ef3fa31c270234d01eba81d7))

## [2020.21.1](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2020.21.0...bc-radiance-2020.21.1) (2026-11-26)


### Fixes

* **rsc14:** name the engine's early host-room refusal and keep the stored plan it did not invalidate ([#1658](https://github.com/audiagentic/bigcherry/issues/1658)) ([90800d9](https://github.com/audiagentic/bigcherry/commit/90800d93574d8f9a72ca75948def5c557f4aa67c))

## [2020.21.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2020.20.0...bc-radiance-2020.21.0) (2026-11-26)


### New and changed

* **rsc02:** archive rad0009, delete the manifest entry, engine entry owned by rad0070 (B2) ([#1652](https://github.com/audiagentic/bigcherry/issues/1652)) ([0480e91](https://github.com/audiagentic/bigcherry/commit/0480e9144ed9afcaae1a35e9737a81cb3e577f1a))
* **rsc02:** owner starts every engine on --config and a sealed admission (B) ([#1639](https://github.com/audiagentic/bigcherry/issues/1639)) ([38e0572](https://github.com/audiagentic/bigcherry/commit/38e05727400a4e9f6a7c09399b5d10147adb340a))

## [2020.20.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2020.19.0...bc-radiance-2020.20.0) (2026-11-25)


### New and changed

* **rsc02:** managed native entry patch rad0070 and engine admission document (A) ([#1635](https://github.com/audiagentic/bigcherry/issues/1635)) ([2570ff8](https://github.com/audiagentic/bigcherry/commit/2570ff8c17ab76fec3d40a16464c615f08c5c4aa))

## [2020.19.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2020.18.0...bc-radiance-2020.19.0) (2026-11-25)


### New and changed

* **pwr08:** qualify power apply from verified receipts, site per-BDF overrides, probe adapter ([#1630](https://github.com/audiagentic/bigcherry/issues/1630)) ([6f72822](https://github.com/audiagentic/bigcherry/commit/6f7282244aa30fd40b594138e3641e37ace731b1))
* **pwr08:** typed S10 plan to power admission, effective settings in calibration key ([#1632](https://github.com/audiagentic/bigcherry/issues/1632)) ([453bdae](https://github.com/audiagentic/bigcherry/commit/453bdae50c05bcd8e5e0d03827e338cb970fed83))

## [2020.18.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2020.17.1...bc-radiance-2020.18.0) (2026-11-25)


### New and changed

* **serving:** x-bigcherry.power.profile selects a profile of one power-profiles.yaml; --power-profile is removed ([#1622](https://github.com/audiagentic/bigcherry/issues/1622)) ([ef36976](https://github.com/audiagentic/bigcherry/commit/ef369769d6ff160421246fed18605d9b091976e4))

## [2020.17.1](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2020.17.0...bc-radiance-2020.17.1) (2026-11-25)


### Fixes

* **serving:** mixed-architecture tensor-parallel ranks resolve their power settings per architecture ([#1619](https://github.com/audiagentic/bigcherry/issues/1619)) ([d3a70b3](https://github.com/audiagentic/bigcherry/commit/d3a70b358f0366388a2ab70c8304162f1cdb57f8))

## [2020.17.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2020.16.0...bc-radiance-2020.17.0) (2026-11-25)


### New and changed

* **radiance:** the IQR GEMM family as the third owned unit in bc-iqr; rad0065 retired ([#1603](https://github.com/audiagentic/bigcherry/issues/1603)) ([358336f](https://github.com/audiagentic/bigcherry/commit/358336fae467bec0e15ef271b7c9c473a47f5bd0))

## [2020.16.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2020.15.0...bc-radiance-2020.16.0) (2026-11-25)


### New and changed

* **radiance:** the vocabulary head as the second owned IQR unit in bc-iqr ([#1599](https://github.com/audiagentic/bigcherry/issues/1599)) ([10f6fea](https://github.com/audiagentic/bigcherry/commit/10f6fea6b1db0db0f9932bc62d33f08c687c104c))

## [2020.15.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2020.14.1...bc-radiance-2020.15.0) (2026-11-25)


### New and changed

* **radiance:** bc-iqr overlay plugin with the embedding gather; pin-triage origin drift ([#1596](https://github.com/audiagentic/bigcherry/issues/1596)) ([ddfe31e](https://github.com/audiagentic/bigcherry/commit/ddfe31e6a106ac2deb8bf618921e9eb832927cb1))

## [2020.14.1](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2020.14.0...bc-radiance-2020.14.1) (2026-11-25)


### Fixes

* **build:** track generated inputs and guard release artifacts ([#1574](https://github.com/audiagentic/bigcherry/issues/1574)) ([cf10a24](https://github.com/audiagentic/bigcherry/commit/cf10a24158f7f536ed5d84ca498a246f0c1bf947))

## [2020.14.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2020.13.0...bc-radiance-2020.14.0) (2026-11-25)


### New and changed

* **patch:** kernel unit ownership in patch metadata, a shared-unit record, and a naming lint (RCS19) ([#1580](https://github.com/audiagentic/bigcherry/issues/1580)) ([04a043e](https://github.com/audiagentic/bigcherry/commit/04a043e415b23b87190e0d8c9025824125ff0951))

## [2020.13.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2020.12.0...bc-radiance-2020.13.0) (2026-11-25)


### New and changed

* **lab:** unit harness (RCS25): build one unit family, check resources, hashes and replay against the shipped library ([#1565](https://github.com/audiagentic/bigcherry/issues/1565)) ([24afc89](https://github.com/audiagentic/bigcherry/commit/24afc89ff30e54e2df3a4b271080ec59d08b6a6d))

## [2020.12.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2020.11.5...bc-radiance-2020.12.0) (2026-11-25)


### New and changed

* **patch:** promote rad0065_iqr_fused_gfx1201 ([#1554](https://github.com/audiagentic/bigcherry/issues/1554)) ([8a3950b](https://github.com/audiagentic/bigcherry/commit/8a3950bdac4e89bbda4198209a6ce3bacdc386ca))

## [2020.11.5](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2020.11.4...bc-radiance-2020.11.5) (2026-11-25)


### Performance

* **radiance:** untested gfx1201 fused single-band IQR prefill patch (rad0065), de-conflicted from the libr3 rewrites ([#1538](https://github.com/audiagentic/bigcherry/issues/1538)) ([b0dafc7](https://github.com/audiagentic/bigcherry/commit/b0dafc7ae81bee64b1679cb1e4254d1f65a6ca3b))

## [2020.11.4](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2020.11.3...bc-radiance-2020.11.4) (2026-11-24)


### Performance

* **libr3:** fused single-band IQR prefill tile (65-128 rows, no global plane) ([#1530](https://github.com/audiagentic/bigcherry/issues/1530)) ([c2cb8c1](https://github.com/audiagentic/bigcherry/commit/c2cb8c17b81b618a158c2ae325ba9c09171798c2))

## [2020.11.3](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2020.11.2...bc-radiance-2020.11.3) (2026-11-24)


### Performance

* **libr3:** native rewrites for the rotated IQR embedding gather, the NT4 vocabulary head and chained long 16-row tiles ([#1527](https://github.com/audiagentic/bigcherry/issues/1527)) ([bced315](https://github.com/audiagentic/bigcherry/commit/bced315cb24b0d1c5286dea7bbe71be64215e4be))

## [2020.11.2](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2020.11.1...bc-radiance-2020.11.2) (2026-11-24)


### Fixes

* **radiance:** host-facts records drop the kernel builder's account and machine; forbidden-term email scan is linear on long lines ([#1517](https://github.com/audiagentic/bigcherry/issues/1517)) ([b987274](https://github.com/audiagentic/bigcherry/commit/b987274ea66ab7e249139a1d8acfdfea442cf5f6))

## [2020.11.1](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2020.11.0...bc-radiance-2020.11.1) (2026-11-24)


### Performance

* **libr3:** keep the IQR wide tile's integer sums native per scale block (17-64 rows -80%) ([#1515](https://github.com/audiagentic/bigcherry/issues/1515)) ([bc04229](https://github.com/audiagentic/bigcherry/commit/bc042299e64fc7a9cbfdc5f8c48b7453617751d8))

## [2020.11.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2020.10.0...bc-radiance-2020.11.0) (2026-11-24)


### New and changed

* **radiance:** selectable IQR-V4 (6-bit) model configs for three cards and the long layout ([#1509](https://github.com/audiagentic/bigcherry/issues/1509)) ([771d897](https://github.com/audiagentic/bigcherry/commit/771d897484b94f15e4ccc1fd50c1ae44d7e4f2cc))

## [2020.10.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2020.9.2...bc-radiance-2020.10.0) (2026-11-24)


### New and changed

* **patch:** promote rad0064_owned_weighted_head ([#1508](https://github.com/audiagentic/bigcherry/issues/1508)) ([abedaf2](https://github.com/audiagentic/bigcherry/commit/abedaf26550257ad04b7b01c38490d0421421850))


### Performance

* **libr3:** load the IQR 16-row tile's token and weight fragments natively (IQR -1.2..-4.0% ms/step) ([#1507](https://github.com/audiagentic/bigcherry/issues/1507)) ([7692621](https://github.com/audiagentic/bigcherry/commit/76926216cfc2a098324685a89b635bbf488ace8f))

## [2020.9.2](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2020.9.1...bc-radiance-2020.9.2) (2026-11-24)


### Performance

* **libr3:** keep the IQR 16-row tile's integer sums native per scale group (IQR 1/6/8 streams -13/-19/-14%) ([#1505](https://github.com/audiagentic/bigcherry/issues/1505)) ([c681ba8](https://github.com/audiagentic/bigcherry/commit/c681ba8c41bf85a781778a3202c687ab87898e05))

## [2020.9.1](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2020.9.0...bc-radiance-2020.9.1) (2026-11-24)


### Performance

* **libr3:** keep the vocabulary head's integer sums native per scale block (IQR 6 streams -34%) ([#1501](https://github.com/audiagentic/bigcherry/issues/1501)) ([abcbb1f](https://github.com/audiagentic/bigcherry/commit/abcbb1f5eaf35f8b91119bad618250c71579ec13))
* **radiance:** uneven ownership accepts a vocabulary-weighted head (rad0064) ([#1498](https://github.com/audiagentic/bigcherry/issues/1498)) ([f8c4e99](https://github.com/audiagentic/bigcherry/commit/f8c4e99ce0d57638af171093243a4cbae8dd99e3))

## [2020.9.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2020.8.7...bc-radiance-2020.9.0) (2026-11-24)


### New and changed

* **radiance:** cut the vocabulary head for any rank count (rad0063, untested package) ([#1497](https://github.com/audiagentic/bigcherry/issues/1497)) ([37da96c](https://github.com/audiagentic/bigcherry/commit/37da96c46395c892a17d62a51383b396b8256e65))

## [2020.8.7](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2020.8.6...bc-radiance-2020.8.7) (2026-11-24)


### Fixes

* **serving:** a stop during the measured writer ends cleanly; report classification at the deadline ([#1490](https://github.com/audiagentic/bigcherry/issues/1490)) ([e48e6d0](https://github.com/audiagentic/bigcherry/commit/e48e6d0ec38bee2704c2cc30f92a2da585739152))

## [2020.8.6](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2020.8.5...bc-radiance-2020.8.6) (2026-11-23)


### Performance

* **libr3:** keep decode attention's WMMA sums native on the reached int8 and fp8 forms ([#1468](https://github.com/audiagentic/bigcherry/issues/1468)) ([2bb15b3](https://github.com/audiagentic/bigcherry/commit/2bb15b3f1bf94971f4a9c90218af59866bd25993))

## [2020.8.5](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2020.8.4...bc-radiance-2020.8.5) (2026-11-23)


### Performance

* **libr3:** derive the K-parallel look-ahead from register occupancy (IQ8R 17-32 rows -5..-16%) ([#1462](https://github.com/audiagentic/bigcherry/issues/1462)) ([8debbf9](https://github.com/audiagentic/bigcherry/commit/8debbf9edb6ff3d2a326fab4b8a520489997f381))

## [2020.8.4](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2020.8.3...bc-radiance-2020.8.4) (2026-11-23)


### Performance

* **libr3:** keep the logits head's 17-32 row int8 partials native per scale block ([#1457](https://github.com/audiagentic/bigcherry/issues/1457)) ([bf37039](https://github.com/audiagentic/bigcherry/commit/bf370391f5f2d05e04ee466a510d0a542d0cc8b1))

## [2020.8.3](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2020.8.2...bc-radiance-2020.8.3) (2026-11-23)


### Performance

* **libr3:** serve the rotated 4-bit drafter row at 17-64 rows as 16-token launches (3.9x) ([#1453](https://github.com/audiagentic/bigcherry/issues/1453)) ([a11cab5](https://github.com/audiagentic/bigcherry/commit/a11cab58a37c0ae4e39a9c0020565d1e69d247ad))

## [2020.8.2](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2020.8.1...bc-radiance-2020.8.2) (2026-11-23)


### Performance

* **libr3:** keep K-parallel int8 WMMA sums native per scale group (-28% nt2, -5% nt1) ([#1450](https://github.com/audiagentic/bigcherry/issues/1450)) ([9e9dd68](https://github.com/audiagentic/bigcherry/commit/9e9dd689c7926f7e96648a33d1510329f6a429be))

## [2020.8.1](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2020.8.0...bc-radiance-2020.8.1) (2026-11-23)


### Performance

* **libr3:** keep the IQ8R K-parallel tile's 256-K unit loop rolled at two or more token tiles (VTP37) ([#1442](https://github.com/audiagentic/bigcherry/issues/1442)) ([29346d9](https://github.com/audiagentic/bigcherry/commit/29346d96b62c461cf4a600c04be2461e382771f0))

## [2020.8.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2020.7.0...bc-radiance-2020.8.0) (2026-11-23)


### New and changed

* **serving:** wire the calibrating live policy through the manifest (off by default) ([#1384](https://github.com/audiagentic/bigcherry/issues/1384)) ([db97ee9](https://github.com/audiagentic/bigcherry/commit/db97ee90c3b60fb74ba748cc10919fec1a184281))

## [2020.7.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2020.6.0...bc-radiance-2020.7.0) (2026-11-23)


### New and changed

* **moe-remote:** calibrate the live policy from live heat (off by default) ([#1381](https://github.com/audiagentic/bigcherry/issues/1381)) ([7f88e6a](https://github.com/audiagentic/bigcherry/commit/7f88e6a39b13df8d09c8689cd6ac2a86549af9ee))
* **serving:** ingest the helper's calibration record from its log (off by default) ([#1375](https://github.com/audiagentic/bigcherry/issues/1375)) ([6bf0712](https://github.com/audiagentic/bigcherry/commit/6bf0712e17e90efc80f07240e7676da9bd340f60))

## [2020.6.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2020.5.1...bc-radiance-2020.6.0) (2026-11-23)


### New and changed

* **ltx:** pipeline the issued TP FFN with reductions on the second lane ([#1416](https://github.com/audiagentic/bigcherry/issues/1416)) ([f7355c5](https://github.com/audiagentic/bigcherry/commit/f7355c52bb3e5ea4ee6aa315a1da785e8cdeefb0))

## [2020.5.1](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2020.5.0...bc-radiance-2020.5.1) (2026-11-22)


### Fixes

* **tests:** the admission ledger shutdown check no longer depends on which thread runs first ([#1417](https://github.com/audiagentic/bigcherry/issues/1417)) ([9f3a640](https://github.com/audiagentic/bigcherry/commit/9f3a64007f651d2570e6b7fec83bbca11597306e))

## [2020.5.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2020.4.0...bc-radiance-2020.5.0) (2026-11-22)


### New and changed

* **serving:** bc-serve quality applies forced placement steps before scoring ([#1385](https://github.com/audiagentic/bigcherry/issues/1385)) ([110518d](https://github.com/audiagentic/bigcherry/commit/110518d9f970977935c55e3f83fd89d6870535ce))

## [2020.4.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2020.3.0...bc-radiance-2020.4.0) (2026-11-22)


### New and changed

* **ltx:** declare the TP3 FFN, modulation and gated residual across all DiT blocks ([#1407](https://github.com/audiagentic/bigcherry/issues/1407)) ([d98914b](https://github.com/audiagentic/bigcherry/commit/d98914ba92bff208849c3a5c7af94057760117c2))

## [2020.3.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2020.2.2...bc-radiance-2020.3.0) (2026-11-22)


### New and changed

* **serving:** bc-serve quality records a KL reference; helper-kld records its own ([#1365](https://github.com/audiagentic/bigcherry/issues/1365)) ([21d5002](https://github.com/audiagentic/bigcherry/commit/21d50020a73d57bc6edfe4ea439825a4fe9d92f9))


### Fixes

* **serving:** authorize power apply by AGENT_INSTANCE only ([#1369](https://github.com/audiagentic/bigcherry/issues/1369)) ([b8f544e](https://github.com/audiagentic/bigcherry/commit/b8f544e36ef728e1ae2f60edcd161bdc00d70768))

## [2020.2.2](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2020.2.1...bc-radiance-2020.2.2) (2026-11-22)


### Fixes

* **serving:** a stored plan replays under the config that stored it ([#1388](https://github.com/audiagentic/bigcherry/issues/1388)) ([8bfd3eb](https://github.com/audiagentic/bigcherry/commit/8bfd3eb0f1c730bc30d72860816683429ccf8ee5))


### Performance

* a start hashes neither the runtime nor the installed prefix when nothing changed ([#1330](https://github.com/audiagentic/bigcherry/issues/1330)) ([336942d](https://github.com/audiagentic/bigcherry/commit/336942dff18b41dfed652a291218e2000769aae3))
* run the session tests as four balanced CTest groups and ctest in parallel ([#1343](https://github.com/audiagentic/bigcherry/issues/1343)) ([ca3d68d](https://github.com/audiagentic/bigcherry/commit/ca3d68df282c15c1638321b0b5cb3bb471cdddec))

## [2020.2.1](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2020.2.0...bc-radiance-2020.2.1) (2026-11-22)


### Fixes

* **radiance:** use registered tag for diagnostic IQ8R patch ([222f600](https://github.com/audiagentic/bigcherry/commit/222f6000b7e8dc601a8f5952dd906ba4c13fd069))


### Performance

* **moe-remote:** time the helper expert bootstrap stages at startup ([#1347](https://github.com/audiagentic/bigcherry/issues/1347)) ([ac4e07e](https://github.com/audiagentic/bigcherry/commit/ac4e07e7e04e2ec2fe82f576a8fd3b4cdc3e3d5e))

## [2020.2.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2020.1.2...bc-radiance-2020.2.0) (2026-11-22)


### New and changed

* **serving:** name why a stored plan was or was not reused ([#1332](https://github.com/audiagentic/bigcherry/issues/1332)) ([437a735](https://github.com/audiagentic/bigcherry/commit/437a73571c843c8ea35eefead595e33a62add3a3))


### Fixes

* **lab:** profile helpers through the native owner without broad process kills ([#1331](https://github.com/audiagentic/bigcherry/issues/1331)) ([e146b9b](https://github.com/audiagentic/bigcherry/commit/e146b9bd23516e148050d456c8d0f7752397049b))
* **serving:** decide a second prefix of the same release as a carry up front ([#1344](https://github.com/audiagentic/bigcherry/issues/1344)) ([223158b](https://github.com/audiagentic/bigcherry/commit/223158b53e7bd1e7477d6e9ab96f74c587c75bc1))
* **serving:** replay a stored plan for the same config and the same run ([#1341](https://github.com/audiagentic/bigcherry/issues/1341)) ([4a8ce39](https://github.com/audiagentic/bigcherry/commit/4a8ce3907d2827f26d0793b05bd6cec9045307b0))
* **serving:** the session control socket refuses unsafe permissions and other users ([#1339](https://github.com/audiagentic/bigcherry/issues/1339)) ([8f38f51](https://github.com/audiagentic/bigcherry/commit/8f38f51bcd66ac53040c63672001f610036e053b))

## [2020.1.2](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2020.1.1...bc-radiance-2020.1.2) (2026-11-22)


### Fixes

* **serving:** the stored-plan key excludes per-start values of helper configs ([#1319](https://github.com/audiagentic/bigcherry/issues/1319)) ([7e6ef9e](https://github.com/audiagentic/bigcherry/commit/7e6ef9ec4ec2c5bfcee8fba8dae6adbbad78992e))

## [2020.1.1](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2020.1.0...bc-radiance-2020.1.1) (2026-11-22)


### Performance

* **serving:** compute the runtime identity once per start ([#1305](https://github.com/audiagentic/bigcherry/issues/1305)) ([bbd998b](https://github.com/audiagentic/bigcherry/commit/bbd998b7f30b24746060c7eba2aa35bcd38539d8))

## [2020.1.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2020.0.1...bc-radiance-2020.1.0) (2026-11-22)


### New and changed

* **radiance:** engine-owned remote-MoE generation replaces the process-global registry (RUM06) ([#1272](https://github.com/audiagentic/bigcherry/issues/1272)) ([e8fea77](https://github.com/audiagentic/bigcherry/commit/e8fea775d7c948a0c17147b5861e629a21e2ab2c))

## [2020.0.1](https://github.com/audiagentic/bigcherry/compare/bc-radiance-2020.0.0...bc-radiance-2020.0.1) (2026-11-22)


### Fixes

* **radiance:** a different installed build reuses the stored plan (runtime home is not part of the key) ([#1286](https://github.com/audiagentic/bigcherry/issues/1286)) ([a21694e](https://github.com/audiagentic/bigcherry/commit/a21694e7fc996335ddef13467b5a60ba76fe5d07))

## [2020.0.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-1170.38.0...bc-radiance-2020.0.0) (2026-11-22)


### New and changed

* **radiance:** rad0055 opt-in per-rank step phase trace for native serving (RUM09) ([#1269](https://github.com/audiagentic/bigcherry/issues/1269)) ([9c218aa](https://github.com/audiagentic/bigcherry/commit/9c218aad0ec1002b531f36e9e70eea8583a2600b))

## [1170.38.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-1170.37.0...bc-radiance-1170.38.0) (2026-11-22)


### New and changed

* **radiance:** a named start reuses the last measured plan; model identity is stat-based ([#1275](https://github.com/audiagentic/bigcherry/issues/1275)) ([0856a60](https://github.com/audiagentic/bigcherry/commit/0856a60e151b69194fc6773dff4555f21a4bb5e1))
* **radiance:** a named start under another build seals the stored measurement again instead of measuring ([#1279](https://github.com/audiagentic/bigcherry/issues/1279)) ([b84303f](https://github.com/audiagentic/bigcherry/commit/b84303f674d78b64f2fa2e9be027bc729c9156f5))

## [1170.37.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-1170.36.0...bc-radiance-1170.37.0) (2026-11-21)


### New and changed

* **radiance:** migrate to upstream 2.2.0 native serving ([#1167](https://github.com/audiagentic/bigcherry/issues/1167)) ([4cb1925](https://github.com/audiagentic/bigcherry/commit/4cb1925c12f8c0c62127c08951bdcaffaa9a4159))

## [1170.36.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-1170.35.0...bc-radiance-1170.36.0) (2026-11-20)


### New and changed

* **core:** sealed measurement-start host facts for Radiance records (MRC02) ([#1238](https://github.com/audiagentic/bigcherry/issues/1238)) ([1f5f6a1](https://github.com/audiagentic/bigcherry/commit/1f5f6a1a5e31bafa10ba8aafd9a2b7f313dc3984))

## [1170.35.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-1170.34.0...bc-radiance-1170.35.0) (2026-11-20)


### New and changed

* **core:** Radiance feature registry and strict production status (MRC03) ([#1230](https://github.com/audiagentic/bigcherry/issues/1230)) ([71acad4](https://github.com/audiagentic/bigcherry/commit/71acad45621c1e68cf6df90778a64b4d9c3b5d4a))

## [1170.34.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-1170.33.0...bc-radiance-1170.34.0) (2026-11-19)


### New and changed

* **calibration:** platform calibration-record store v1 (MRC04 slice 1) ([#1199](https://github.com/audiagentic/bigcherry/issues/1199)) ([84b2065](https://github.com/audiagentic/bigcherry/commit/84b2065ef6387aca6bf667a0292f6b42d3658211))
* **measurement:** native calibration and lab probes as run records (MRC06 slice 3) ([#1209](https://github.com/audiagentic/bigcherry/issues/1209)) ([82fa90e](https://github.com/audiagentic/bigcherry/commit/82fa90e0f90403f98272d430c6c903c77610822e))


### Fixes

* **radiance:** derive helper.combine_threads from the discovered CPUs ([#1200](https://github.com/audiagentic/bigcherry/issues/1200)) ([fccaceb](https://github.com/audiagentic/bigcherry/commit/fccaceb12a476c2ceddb9fbd75e7699bada31b26))
* **radiance:** measure the combine thread knee and derive from the affinity set ([#1206](https://github.com/audiagentic/bigcherry/issues/1206)) ([d90c57e](https://github.com/audiagentic/bigcherry/commit/d90c57e40c711e9408a2d0544520a39d77c4124f))

## [1170.33.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-1170.32.5...bc-radiance-1170.33.0) (2026-11-19)


### New and changed

* **radiance:** build with the FFmpeg media decoder; image input modes measured ([#1189](https://github.com/audiagentic/bigcherry/issues/1189)) ([5820391](https://github.com/audiagentic/bigcherry/commit/5820391c817571a66033d27e8981afeee8c08b42))
* **radiance:** ship bf16_i8 KV as named configs (TP3 27B, Flash-Next at 4 sessions) with evidence ([#1184](https://github.com/audiagentic/bigcherry/issues/1184)) ([358ddd1](https://github.com/audiagentic/bigcherry/commit/358ddd197de6e96310033ae69e6ff90b4ef17b29))
* **serving:** publish native feature states at startup ([#1195](https://github.com/audiagentic/bigcherry/issues/1195)) ([7c73af9](https://github.com/audiagentic/bigcherry/commit/7c73af98fb5b23a32a1309cc2b4b5551dfda371a))


### Fixes

* **radiance:** ship release heat seeds and default session recording ([#1197](https://github.com/audiagentic/bigcherry/issues/1197)) ([bf27b43](https://github.com/audiagentic/bigcherry/commit/bf27b433839cdbed161f301c564b7893b398b407))

## [1170.32.5](https://github.com/audiagentic/bigcherry/compare/bc-radiance-1170.32.4...bc-radiance-1170.32.5) (2026-11-19)


### Fixes

* **serving:** accept the boot placement in the runtime policy receipt ([#1176](https://github.com/audiagentic/bigcherry/issues/1176)) ([fd6dbcd](https://github.com/audiagentic/bigcherry/commit/fd6dbcd09a015eb9d32e55d6eb6ecb846b131fcc))
* **serving:** hash GPU identity, not live VRAM use, in the S8 inventory digest ([#1181](https://github.com/audiagentic/bigcherry/issues/1181)) ([f47633e](https://github.com/audiagentic/bigcherry/commit/f47633e917da9e7768112006d2fcce224f7684a5))
* **serving:** live-policy calibration has its own key, shared by the calibration run and production ([#1169](https://github.com/audiagentic/bigcherry/issues/1169)) ([25ac566](https://github.com/audiagentic/bigcherry/commit/25ac566b95401e105a90842b7ba863c69233c289))
* **serving:** re-read a mismatched heat proof for the declared publication period and name the differing field ([#1183](https://github.com/audiagentic/bigcherry/issues/1183)) ([5e814a1](https://github.com/audiagentic/bigcherry/commit/5e814a1d8947de8b1c8de2f8406435af96a6b6c6))
* **serving:** refuse unwatermarked calibration heat and bound the no-feed wait ([#1162](https://github.com/audiagentic/bigcherry/issues/1162)) ([1e4bc57](https://github.com/audiagentic/bigcherry/commit/1e4bc572304f1b60206cb5359e4614e11fcfd5b3))
* **serving:** replay a stored policy-on manifest for an unchanged config ([#1177](https://github.com/audiagentic/bigcherry/issues/1177)) ([409d3a1](https://github.com/audiagentic/bigcherry/commit/409d3a1b0fdf67e3a9ab775f39331e6667992482))
* **serving:** wait for the first counted heat snapshot at startup and name the failing check in a heat refusal ([#1174](https://github.com/audiagentic/bigcherry/issues/1174)) ([9aa70b0](https://github.com/audiagentic/bigcherry/commit/9aa70b0623a5be6ec36fa7356995699d1ba0c776))

## [1170.32.4](https://github.com/audiagentic/bigcherry/compare/bc-radiance-1170.32.3...bc-radiance-1170.32.4) (2026-11-18)


### Fixes

* **serving:** keep recording-only heat observational ([#1151](https://github.com/audiagentic/bigcherry/issues/1151)) ([65644df](https://github.com/audiagentic/bigcherry/commit/65644df6571efa80a019232ecfa517385db87ed5))

## [1170.32.3](https://github.com/audiagentic/bigcherry/compare/bc-radiance-1170.32.2...bc-radiance-1170.32.3) (2026-11-18)


### Fixes

* **serving:** wait for helper VRAM release before the final manifest write ([#1147](https://github.com/audiagentic/bigcherry/issues/1147)) ([ec0ca83](https://github.com/audiagentic/bigcherry/commit/ec0ca833bf89280453dcb4a5b5af9bbd7b6b0793))

## [1170.32.2](https://github.com/audiagentic/bigcherry/compare/bc-radiance-1170.32.1...bc-radiance-1170.32.2) (2026-11-18)


### Fixes

* **release:** trim the engine asset (debug split, no benchmark catalogs) ([#1143](https://github.com/audiagentic/bigcherry/issues/1143)) ([758a426](https://github.com/audiagentic/bigcherry/commit/758a42656daa0b2927b28aa82aea0a3717a584d8))

## [1170.32.1](https://github.com/audiagentic/bigcherry/compare/bc-radiance-1170.32.0...bc-radiance-1170.32.1) (2026-11-18)


### Fixes

* **release:** refuse unflagged engine downgrades ([#1122](https://github.com/audiagentic/bigcherry/issues/1122)) ([1ec2465](https://github.com/audiagentic/bigcherry/commit/1ec24652bc72019cf794095092171facbb47e88e))
* **serving:** verify installed release before native startup ([#1121](https://github.com/audiagentic/bigcherry/issues/1121)) ([b305cdd](https://github.com/audiagentic/bigcherry/commit/b305cdd35c722423e136144890d1abeeb44f1bfa))

## [1170.32.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-1170.31.0...bc-radiance-1170.32.0) (2026-11-18)


### New and changed

* **radiance:** enforce declared component coupling on pin bumps ([#1114](https://github.com/audiagentic/bigcherry/issues/1114)) ([4012cbe](https://github.com/audiagentic/bigcherry/commit/4012cbe32c832cc6388e883a68a6e61805948499))


### Fixes

* **serving:** preflight calibration policy and reconcile S10 provenance ([#1118](https://github.com/audiagentic/bigcherry/issues/1118)) ([ce7b591](https://github.com/audiagentic/bigcherry/commit/ce7b5913ddb8f89d063a3ed45262aa31df4c0949))

## [1170.31.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-1170.30.0...bc-radiance-1170.31.0) (2026-11-18)


### New and changed

* **serving:** add native observe-only lab experiment mode ([#1095](https://github.com/audiagentic/bigcherry/issues/1095)) ([9293d53](https://github.com/audiagentic/bigcherry/commit/9293d537119596d407e53d8340714229c324d508))


### Fixes

* **serving:** preflight calibration prompts before child admission ([#1099](https://github.com/audiagentic/bigcherry/issues/1099)) ([1b4fb4b](https://github.com/audiagentic/bigcherry/commit/1b4fb4b331d83c3ca4cf785b7e5abbed96f48f84))

## [1170.30.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-1170.29.0...bc-radiance-1170.30.0) (2026-11-18)


### New and changed

* **release:** add native verified engine installation and rollback ([#1079](https://github.com/audiagentic/bigcherry/issues/1079)) ([3b61388](https://github.com/audiagentic/bigcherry/commit/3b613883c7eccdc1cbbbbbde879de361774a5e34))

## [1170.29.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-1170.28.0...bc-radiance-1170.29.0) (2026-11-17)


### New and changed

* **radiance:** launch-sized LDS for GEMV kernels and pre-launch dispatch to grouped GEMM (RCS13 step 2) ([#946](https://github.com/audiagentic/bigcherry/issues/946)) ([0b93cb8](https://github.com/audiagentic/bigcherry/commit/0b93cb8840ccc46e9cf6d78271b7d6ac375061b3))
* **serving:** inspect named configs with native bc-serve ([#1078](https://github.com/audiagentic/bigcherry/issues/1078)) ([f14245a](https://github.com/audiagentic/bigcherry/commit/f14245a0407c9648118ea4f87ff9f3c55d15e805))


### Fixes

* **serving:** close RSC02 step 5 replay review findings ([#1069](https://github.com/audiagentic/bigcherry/issues/1069)) ([9549aa6](https://github.com/audiagentic/bigcherry/commit/9549aa603af95234693a48c65d09647ea9f41dc0))
* **serving:** finalize RSC02 replay validation and lint ([#1074](https://github.com/audiagentic/bigcherry/issues/1074)) ([eb2fc8e](https://github.com/audiagentic/bigcherry/commit/eb2fc8e6a1649a35f765b048f580c7cd62847143))

## [1170.28.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-1170.27.0...bc-radiance-1170.28.0) (2026-11-17)


### New and changed

* **patch:** migrate diagnostics to the diagnostic state; enforce source-class states (PRQ05) ([#1005](https://github.com/audiagentic/bigcherry/issues/1005)) ([a81b2cf](https://github.com/audiagentic/bigcherry/commit/a81b2cfbbef93841e3d059f78eeff43fd4754e1e))
* **patch:** promote rad0037_bf16_fp8_kv, rad0038_bf16_i8_kv, rad0040_kv_layout_table, rad0041_kv_b16_flashnext ([#1033](https://github.com/audiagentic/bigcherry/issues/1033)) ([ff48b48](https://github.com/audiagentic/bigcherry/commit/ff48b48ad81b8632d521ade80b9b201bef636b9d))
* **radiance:** inactive credited heat source, policy oracle and heat ring (RHP02 B1, B2) ([#1010](https://github.com/audiagentic/bigcherry/issues/1010)) ([38086f3](https://github.com/audiagentic/bigcherry/commit/38086f33e364656b1ed4bcbabc799826235ab7ec))
* **radiance:** inactive moe heat observer ABI package rad0031 (RHP02 slice A) ([#942](https://github.com/audiagentic/bigcherry/issues/942)) ([6192d18](https://github.com/audiagentic/bigcherry/commit/6192d183fadcd93bb001e0cfac4d060344903287))
* **radiance:** live v26 topology cutover (RCS14) ([#1014](https://github.com/audiagentic/bigcherry/issues/1014)) ([d032876](https://github.com/audiagentic/bigcherry/commit/d032876232039378017a31ae1cd0d4456ce154ff))
* **serving:** add guarded power transaction and diagnostics ([#1040](https://github.com/audiagentic/bigcherry/issues/1040)) ([77881c9](https://github.com/audiagentic/bigcherry/commit/77881c9059783088a881129246ee1f68b124e75d))
* **serving:** bind RSC02 power and runtime guards ([#1055](https://github.com/audiagentic/bigcherry/issues/1055)) ([9ea4c83](https://github.com/audiagentic/bigcherry/commit/9ea4c83bbed760fcbf01f0b2765b575b57f281c9))
* **serving:** replay stored manifests for named configurations ([#1066](https://github.com/audiagentic/bigcherry/issues/1066)) ([dc6c6da](https://github.com/audiagentic/bigcherry/commit/dc6c6daf165143cc0a5c28b401859fff849d33dc))
* **serving:** rewrite RSC02 session owner and resource helpers ([#1043](https://github.com/audiagentic/bigcherry/issues/1043)) ([1c55c6d](https://github.com/audiagentic/bigcherry/commit/1c55c6dd147fff452bf0452ce66ea7cea703f414))


### Fixes

* **moe-remote:** align prepared lane buffers with shared footprint ([#1056](https://github.com/audiagentic/bigcherry/issues/1056)) ([8c10d1c](https://github.com/audiagentic/bigcherry/commit/8c10d1cea356ea4e1e41e2df4ef630e1bb9fa1d0))
* **radiance:** remeasure host pool without changing owner map ([#1058](https://github.com/audiagentic/bigcherry/issues/1058)) ([e28734f](https://github.com/audiagentic/bigcherry/commit/e28734f097fe7c0ff59415ecfe0494271a1e22a0))
* **serving:** bind heat guard to producer snapshots and engine launch ([#1067](https://github.com/audiagentic/bigcherry/issues/1067)) ([54c0169](https://github.com/audiagentic/bigcherry/commit/54c01698f9e5c7d0fec0f7b8a7f4c08ebeb98d13))
* **serving:** gate GPU starts and validate calibration evidence ([#1059](https://github.com/audiagentic/bigcherry/issues/1059)) ([0043301](https://github.com/audiagentic/bigcherry/commit/0043301dd35cbfbe428c972edddf9a71f4ad53a4))

## [1170.27.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-1170.26.0...bc-radiance-1170.27.0) (2026-11-16)


### New and changed

* **patch:** diagnostic patch state and source classes; where-it-builds rule (PRQ05) ([#995](https://github.com/audiagentic/bigcherry/issues/995)) ([b82d843](https://github.com/audiagentic/bigcherry/commit/b82d843610a18454a4119e1ccf7634a7d4189247))
* **patch:** promote rad0005_mp4_ffmpeg6_writer ([#993](https://github.com/audiagentic/bigcherry/issues/993)) ([9355240](https://github.com/audiagentic/bigcherry/commit/9355240770014f12543100913b4fb463f08347b6))
* **patch:** promote rad0012_helper_kernel_config ([#987](https://github.com/audiagentic/bigcherry/issues/987)) ([c096864](https://github.com/audiagentic/bigcherry/commit/c096864722c2b8b801547d52d5a581d727b1b323))
* **patch:** promote rad0016_vtp14_rank_code_selection, rad0017_vtp14_n3_shared_rendezvous, rad0018_vtp14_n2_tp_ownership, rad0019_vtp14_n2_tp_ownership_fp8 ([#983](https://github.com/audiagentic/bigcherry/issues/983)) ([33c8040](https://github.com/audiagentic/bigcherry/commit/33c8040300c4f210f6396f2a31d6e1fdbd444cdc))
* **patch:** promote rad0020_vtp14_tp3_pipelined_prefill, rad0025_multiseq_pipelined_prefill, rad0026_mixed_pipelined_prefill, rad0027_mixed_one_pipelined_prefill ([#984](https://github.com/audiagentic/bigcherry/issues/984)) ([f80314d](https://github.com/audiagentic/bigcherry/commit/f80314d3581e9e3e2956bca3c49e5f62f1cd674e))
* **patch:** promote rad0021_vtp14_weighted_twoshot_3rank, rad0022_tune_pin, rad0024_ts3_decode, rad0031_ts_timeline, rad0032_ts3_duplex, rad0033_ts3_once ([#985](https://github.com/audiagentic/bigcherry/issues/985)) ([0dbfcce](https://github.com/audiagentic/bigcherry/commit/0dbfcce858475a6311b4054ca3e3853908ef8bb7))
* **patch:** promote rad0028_rank_consistent_block_drafts, rad0029_rank_own_split ([#986](https://github.com/audiagentic/bigcherry/issues/986)) ([5c828d8](https://github.com/audiagentic/bigcherry/commit/5c828d80e0e59257b9eaf0958b39d42e8a8dbb7e))
* **patch:** promote rad0030_int8_pipelined_prefill, rad0036_prefill_governor ([#992](https://github.com/audiagentic/bigcherry/issues/992)) ([d9920ee](https://github.com/audiagentic/bigcherry/commit/d9920eef153c33f7dec68efbb718d5433e224e86))
* **radiance:** -long configs use the token-budget prefill governor (VTP42) ([#980](https://github.com/audiagentic/bigcherry/issues/980)) ([e368ff1](https://github.com/audiagentic/bigcherry/commit/e368ff10f2f693ffd7ceaa02abb85012166eb230))
* **radiance:** bf16_fp8 and bf16_i8 KV caches (rad0037, rad0038; VTP43) ([#994](https://github.com/audiagentic/bigcherry/issues/994)) ([9c6f658](https://github.com/audiagentic/bigcherry/commit/9c6f6586cc4ecdd3cf47a3fcac175d91d4b3633a))
* **radiance:** prefill governor replaces the prefill cap, threshold and order options (rad0036; VTP42) ([#978](https://github.com/audiagentic/bigcherry/issues/978)) ([b384cc2](https://github.com/audiagentic/bigcherry/commit/b384cc24e0697ba7f64954a5e78c519d574ec2da))
* **radiance:** prefill order by remaining work, long-prefill threshold and age limit (rad0035, opt-in; VTP41) ([#977](https://github.com/audiagentic/bigcherry/issues/977)) ([fc8c37e](https://github.com/audiagentic/bigcherry/commit/fc8c37e747db3c311e99588d0b57cc48af92a15b))
* **radiance:** production source guard, validated-only and vendor on the pin (PRQ04) ([#990](https://github.com/audiagentic/bigcherry/issues/990)) ([c162ee6](https://github.com/audiagentic/bigcherry/commit/c162ee6426048c9c389d08b977004884ac9fd1ff))


### Fixes

* **patch:** promote rad0023_ar_timeline ([#988](https://github.com/audiagentic/bigcherry/issues/988)) ([2adbfee](https://github.com/audiagentic/bigcherry/commit/2adbfeeee50f8b480eb4032d9f87297e6c328503))
* **radiance:** rad0036 prefill governor is not tagged optimization (no llama.cpp native arm applies) ([#991](https://github.com/audiagentic/bigcherry/issues/991)) ([4e7c47f](https://github.com/audiagentic/bigcherry/commit/4e7c47f27287bd020fb8e2e178b205f893133812))

## [1170.26.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-1170.25.0...bc-radiance-1170.26.0) (2026-11-15)


### New and changed

* **radiance:** cap concurrent long prefills (rad0034, opt-in) and interleave 2 on the -long configs (VTP39) ([#974](https://github.com/audiagentic/bigcherry/issues/974)) ([4b2278a](https://github.com/audiagentic/bigcherry/commit/4b2278a606579a8f9d4e79a2fdd84c956e23ef4d))

## [1170.25.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-1170.24.0...bc-radiance-1170.25.0) (2026-11-15)


### New and changed

* **layout:** opt-in qwen27b-tp3-int8-556 (int8 TP3 split 5,5,6) with its KLD gate (VTP36) ([#957](https://github.com/audiagentic/bigcherry/issues/957)) ([493d020](https://github.com/audiagentic/bigcherry/commit/493d0206682e1e027e96878da255b7e1a7ad6d51))
* **libr3:** selftest pins the narrow int8 GEMM's waves and token tiles (VTP37 3a) ([#970](https://github.com/audiagentic/bigcherry/issues/970)) ([1496f70](https://github.com/audiagentic/bigcherry/commit/1496f7032a8e4e11475ed359d72108dcb3c3174c))
* **moe-remote:** activation slot offsets from the segment's own shape (C01) ([#898](https://github.com/audiagentic/bigcherry/issues/898)) ([2e09e1b](https://github.com/audiagentic/bigcherry/commit/2e09e1bc5c55460e055498c58f6120d783bb66a4))
* **moe-remote:** route cap and expert-count bounds from the segment's own shape (C01) ([#912](https://github.com/audiagentic/bigcherry/issues/912)) ([b945393](https://github.com/audiagentic/bigcherry/commit/b945393cba36417e5fa6ae36e6fb07784393178c))
* **radiance:** bc-serve serve|start|stop|status, the engine-only session owner (RSC02 step 1) ([#963](https://github.com/audiagentic/bigcherry/issues/963)) ([30bc6ad](https://github.com/audiagentic/bigcherry/commit/30bc6ad8c887045920624f94489a56c1dd55a1dd))
* **radiance:** every rank its own VRAM split in an uneven dense world (rad0029); VTP33 ([#923](https://github.com/audiagentic/bigcherry/issues/923)) ([1228236](https://github.com/audiagentic/bigcherry/commit/1228236da9bcaee26479c490552057428035ebaf))
* **radiance:** inactive CreditedEngineSource and old-vs-new policy oracle (RHP02 B1) ([#955](https://github.com/audiagentic/bigcherry/issues/955)) ([18e5bd4](https://github.com/audiagentic/bigcherry/commit/18e5bd4b255b2bdb8fe81eea4c53b1a3c1ce49ff))
* **radiance:** inactive v26 topology geometry and card-free tests (RCS14 gates A-B) ([#941](https://github.com/audiagentic/bigcherry/issues/941)) ([fc30b36](https://github.com/audiagentic/bigcherry/commit/fc30b36a2edfb38b23808fd57cee70b4cad2f33a))
* **radiance:** inactive v26 worker topology, epoch ACK proof and resource plan (RCS14 gate C subset) ([#947](https://github.com/audiagentic/bigcherry/issues/947)) ([08cba6b](https://github.com/audiagentic/bigcherry/commit/08cba6bd6fe2a0d9c8ff904a44d69a21eef126b1))
* **radiance:** int8 TP3 pipelined prefill (rad0030); qwen27b-tp3-int8 turns it on (VTP37) ([#935](https://github.com/audiagentic/bigcherry/issues/935)) ([6764134](https://github.com/audiagentic/bigcherry/commit/676413450b81c8f710c1c0209b1da0c531bf164b))
* **radiance:** libr3 gfx1100 native prefill attention serves KV-split launches (RAD52) ([#969](https://github.com/audiagentic/bigcherry/issues/969)) ([e74567b](https://github.com/audiagentic/bigcherry/commit/e74567baede441dae98e68aa40df05558deb34d9))
* **radiance:** one-shot all-reduce phase timeline (rad0023); VTP31 experiment 2 ([#907](https://github.com/audiagentic/bigcherry/issues/907)) ([d4c625a](https://github.com/audiagentic/bigcherry/commit/d4c625a8d346ba070204b762631d76af8603f991))
* **radiance:** pipeline TP3 prefill in mixed decode+prefill steps (rad0026); VTP31 experiment 9 ([#914](https://github.com/audiagentic/bigcherry/issues/914)) ([ccbe5c0](https://github.com/audiagentic/bigcherry/commit/ccbe5c098ff55027f527172be95e8a0142aa064a))
* **radiance:** pipeline TP3 prefill of one prompt beside decode rows (rad0027); VTP31 experiment 11 ([#916](https://github.com/audiagentic/bigcherry/issues/916)) ([1b336b8](https://github.com/audiagentic/bigcherry/commit/1b336b8e4a14f670e37b976731b2ea7543bc5d89))
* **radiance:** pure GEMV geometry contract and card-free test (RCS13 step 1) ([#937](https://github.com/audiagentic/bigcherry/issues/937)) ([36a8099](https://github.com/audiagentic/bigcherry/commit/36a80997a63921cb608f315804ee23fed59b72ea))
* **radiance:** qwen27b-tp3-capacity layout; VTP33 int8 capacity with rad0029 ([#924](https://github.com/audiagentic/bigcherry/issues/924)) ([9bbc787](https://github.com/audiagentic/bigcherry/commit/9bbc787b005119fb38b05806ada048794b45f025))
* **radiance:** qwen27b-tp3-int8-556 long-context configs, fp8 and bf16 cache ([#966](https://github.com/audiagentic/bigcherry/issues/966)) ([0897e97](https://github.com/audiagentic/bigcherry/commit/0897e973b79907a1246cb7aeeb7d6ce9f604f32d))
* **radiance:** serving configs with named variants (RSC12 slice 1) ([#962](https://github.com/audiagentic/bigcherry/issues/962)) ([a75c8ae](https://github.com/audiagentic/bigcherry/commit/a75c8ae7cc19586b81fed9109566350021661c83))
* **radiance:** the other 12 layouts as configs with parity tests (RSC12 step 4) ([#964](https://github.com/audiagentic/bigcherry/issues/964)) ([e29f631](https://github.com/audiagentic/bigcherry/commit/e29f6318f96d843cbe6d64524b16d8d51ed24b67))
* **radiance:** TP3 layout pipelines prefill from 256 rows; tp-profile lab tool; VTP31 experiments 5-7 ([#910](https://github.com/audiagentic/bigcherry/issues/910)) ([b2add42](https://github.com/audiagentic/bigcherry/commit/b2add42ba5828c3c5f428e32da8110f29fdb4b25))
* **radiance:** VTP36 fused four-piece two-shot all-reduce for TP3 (rad0031-rad0033) ([#954](https://github.com/audiagentic/bigcherry/issues/954)) ([7c41447](https://github.com/audiagentic/bigcherry/commit/7c41447f807d875beb1f528bfaf404e164898621))
* **radiance:** weighted two-shot for three-rank host decode all-reduce (rad0024) ([#908](https://github.com/audiagentic/bigcherry/issues/908)) ([95b8837](https://github.com/audiagentic/bigcherry/commit/95b8837fd3bc1eac84765d9b6ca246aa2cb4e78b))


### Fixes

* **patch:** rad0002 evidence names the work root by variable, not a container path ([#931](https://github.com/audiagentic/bigcherry/issues/931)) ([192cb05](https://github.com/audiagentic/bigcherry/commit/192cb05c70345e60665ca8ddef5fa3e8f22c539a))
* **radiance:** every rank verifies rank 0's DFlash2 draft (rad0028); VTP31 experiment 13 ([#917](https://github.com/audiagentic/bigcherry/issues/917)) ([2e35061](https://github.com/audiagentic/bigcherry/commit/2e35061f26aaee0cfe5bc3f5b0d64315bd474567))
* **radiance:** plan cache key covers tuning settings; launcher --set; 5,5,6 as a setting; VTP36 DMA-lane NO-GO and TP2 ABBA ([#959](https://github.com/audiagentic/bigcherry/issues/959)) ([5b0d46a](https://github.com/audiagentic/bigcherry/commit/5b0d46a9fbf4f361266344caee0e27e2d8ca7ea9))
* **radiance:** rad0029 applies under expert_tiered, the launcher's placement ([#925](https://github.com/audiagentic/bigcherry/issues/925)) ([a86efe6](https://github.com/audiagentic/bigcherry/commit/a86efe625824b44da58017a078af55c08d2b8ccc))
* **radiance:** v2 manifest plan key covers engine tuning and every rank's card ([#960](https://github.com/audiagentic/bigcherry/issues/960)) ([a278c19](https://github.com/audiagentic/bigcherry/commit/a278c19d2aa250f2196a414565648ea67c6b5a32))
* **serving:** engine.kv_cache_dtype takes bf16, the engine's 16-bit cache ([#965](https://github.com/audiagentic/bigcherry/issues/965)) ([8dcf51c](https://github.com/audiagentic/bigcherry/commit/8dcf51c04b8bcb70b06df3b54e836afd652947f7))


### Performance

* **radiance:** libr3 gfx1100 fp8 KV attention - direct E4M3 widening, no late K prefetch in native prefill (RAD53) ([#971](https://github.com/audiagentic/bigcherry/issues/971)) ([34e350b](https://github.com/audiagentic/bigcherry/commit/34e350b924b248d4517a5fcc2d63a99ae4f112fb))
* **radiance:** libr3 gfx1100 narrow 8-bit GEMM at ragged token counts (VTP37 3a); close RAD52 and RAD53 ([#973](https://github.com/audiagentic/bigcherry/issues/973)) ([8241798](https://github.com/audiagentic/bigcherry/commit/824179802b3222ed07e2813ca367273f30747a1b))

## [1170.24.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-1170.23.0...bc-radiance-1170.24.0) (2026-11-12)


### New and changed

* **moe-remote:** size the route-heat scratch from the container's expert count (C10) ([#897](https://github.com/audiagentic/bigcherry/issues/897)) ([80731a1](https://github.com/audiagentic/bigcherry/commit/80731a144691ba47a8e44fe8b045f7afc7141fd8))
* **radiance:** kernel tune pin as a manifest setting; TP3 all-reduce grid (rad0022) ([#904](https://github.com/audiagentic/bigcherry/issues/904)) ([94ca1a2](https://github.com/audiagentic/bigcherry/commit/94ca1a2401e9c93a3e8380acee3a37e2a9a0f434))
* **radiance:** native mixed-architecture tensor parallelism (TP3 XTX+XTX+R9700) with layouts and splits as configuration ([#863](https://github.com/audiagentic/bigcherry/issues/863)) ([d3babe2](https://github.com/audiagentic/bigcherry/commit/d3babe2b7022e4d3e70ad43d6fb093344ed6a2ba))
* **radiance:** the all-reduce grid on the int8 TP3 layout; VTP31 int8 and sweep results ([#905](https://github.com/audiagentic/bigcherry/issues/905)) ([79257a3](https://github.com/audiagentic/bigcherry/commit/79257a31e8922a2e8892927370eb1f2b1a5bb398))

## [1170.23.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-1170.22.0...bc-radiance-1170.23.0) (2026-11-12)


### New and changed

* **rsc11:** publish inactive P1 native measurements ([#887](https://github.com/audiagentic/bigcherry/issues/887)) ([e31e059](https://github.com/audiagentic/bigcherry/commit/e31e05911537c0a6fdd356596ca57cb4fdf044de))
* **rsc11:** switch serving to manifest v2 and delete v1 (S13) ([#891](https://github.com/audiagentic/bigcherry/issues/891)) ([5603c7b](https://github.com/audiagentic/bigcherry/commit/5603c7be5df8862023d6940f7e2d641eae981e8e))

## [1170.22.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-1170.21.0...bc-radiance-1170.22.0) (2026-11-11)


### New and changed

* **power:** support card-probed maximum memory clock ([#882](https://github.com/audiagentic/bigcherry/issues/882)) ([eec042d](https://github.com/audiagentic/bigcherry/commit/eec042d0a0418a03ed7cc3d6a243a4dbab8b1fa2))
* **rsc11:** wire live placement telemetry into inactive v2 receipts (S13 receipts-b) ([#886](https://github.com/audiagentic/bigcherry/issues/886)) ([2aee5ae](https://github.com/audiagentic/bigcherry/commit/2aee5ae3b78035757b39afa9c3dd80c23f893628))

## [1170.21.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-1170.20.0...bc-radiance-1170.21.0) (2026-11-11)


### New and changed

* **rsc11:** stage inactive bounded runtime policy receipts ([#883](https://github.com/audiagentic/bigcherry/issues/883)) ([ff23c8a](https://github.com/audiagentic/bigcherry/commit/ff23c8a444bacdfd4504131743b23047f44e81d1))

## [1170.20.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-1170.19.0...bc-radiance-1170.20.0) (2026-11-11)


### New and changed

* **rsc11:** stage strict inactive native P1 measurement boundary ([#880](https://github.com/audiagentic/bigcherry/issues/880)) ([2bac0a8](https://github.com/audiagentic/bigcherry/commit/2bac0a87ba87df6f53a5de5e62aa515a5c7e7340))

## [1170.19.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-1170.18.0...bc-radiance-1170.19.0) (2026-11-11)


### New and changed

* **rsc11:** publish native live host room from bc-serve ([#872](https://github.com/audiagentic/bigcherry/issues/872)) ([1d1d151](https://github.com/audiagentic/bigcherry/commit/1d1d1517cd27cbad528c6292a57a31b1aa2b16fd))

## [1170.18.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-1170.17.0...bc-radiance-1170.18.0) (2026-11-11)


### New and changed

* **rsc11:** inactive native measured inputs and strict S11 consumer (S13 P1) ([#862](https://github.com/audiagentic/bigcherry/issues/862)) ([14d4886](https://github.com/audiagentic/bigcherry/commit/14d488673ecde9b8679358f1d1690893732b5523))


### Fixes

* **radiance:** observational RHP01 route coverage and RHP02 duplication audit ([#861](https://github.com/audiagentic/bigcherry/issues/861)) ([6d22500](https://github.com/audiagentic/bigcherry/commit/6d22500ab2e44f6f7ad138f9a6c047fdac04857e))

## [1170.17.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-1170.16.0...bc-radiance-1170.17.0) (2026-11-11)


### New and changed

* **rsc11:** implement inactive v2 S10 serving resolver ([#850](https://github.com/audiagentic/bigcherry/issues/850)) ([34b9ae1](https://github.com/audiagentic/bigcherry/commit/34b9ae149a9acad3ca43052c67573fd76ece8a61))

## [1170.16.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-1170.15.0...bc-radiance-1170.16.0) (2026-11-11)


### New and changed

* **rsc11:** resolve measured v2 resources and handoff calibrations (S8) ([#847](https://github.com/audiagentic/bigcherry/issues/847)) ([b5f73b8](https://github.com/audiagentic/bigcherry/commit/b5f73b8f57cf8196e189a77f3da4e779fd1d6be6))

## [1170.15.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-1170.14.0...bc-radiance-1170.15.0) (2026-11-11)


### New and changed

* **radiance:** the tensor-parallel XTX layouts serve bf16 hyper-connection mixing matrices (RAD49) ([#779](https://github.com/audiagentic/bigcherry/issues/779)) ([d77c4f3](https://github.com/audiagentic/bigcherry/commit/d77c4f3be1c88b54aaed8090281e7da6de7d0265))
* **rsc03:** prepare derived v2 serving resource budgets ([#821](https://github.com/audiagentic/bigcherry/issues/821)) ([e3298ee](https://github.com/audiagentic/bigcherry/commit/e3298eea5b35b6527acde4e31ab22e457cfc3902))
* **rsc11:** scaffold inactive serving manifest v2 registry and codecs (S9) ([#845](https://github.com/audiagentic/bigcherry/issues/845)) ([1a3d95c](https://github.com/audiagentic/bigcherry/commit/1a3d95c35dc6380a274a54938bb812d8a353714a))
* **rsc11:** structured pre-weight engine admission refusals (S5) ([#844](https://github.com/audiagentic/bigcherry/issues/844)) ([3609903](https://github.com/audiagentic/bigcherry/commit/3609903a6b69bb2c1ce10d77f62c362c1419e683))


### Fixes

* **moe-remote:** calibration report lines end in a real newline (RHP19) ([#801](https://github.com/audiagentic/bigcherry/issues/801)) ([7ac3a7b](https://github.com/audiagentic/bigcherry/commit/7ac3a7badd0a22bac314f868fa0fea8107c5a14f))
* **radiance:** consume typed manifest for engine R3 configuration (RSC11 S1) ([#818](https://github.com/audiagentic/bigcherry/issues/818)) ([6c7cd43](https://github.com/audiagentic/bigcherry/commit/6c7cd43ef566009f53b8c6c73ece3a1b207f9ea0))
* **rhp19:** bound adaptive drift growth by measured workload ([#836](https://github.com/audiagentic/bigcherry/issues/836)) ([a2cb88f](https://github.com/audiagentic/bigcherry/commit/a2cb88ff73d5b2da932377c84d57de709d3cdf64))
* **rhp19:** bound calibration using measured helper drift horizon ([#833](https://github.com/audiagentic/bigcherry/issues/833)) ([0b937f6](https://github.com/audiagentic/bigcherry/commit/0b937f641f47f6e9851eefdfebfd0591eb8624f2))
* **rhp20:** reject unsupported live-policy helper topology ([#830](https://github.com/audiagentic/bigcherry/issues/830)) ([780bc2d](https://github.com/audiagentic/bigcherry/commit/780bc2d39b7b095ea2beb281a95aac120f66ff41))
* **serving:** no live placement policy on helper arrangements the planner is not built for (RHP20) ([#805](https://github.com/audiagentic/bigcherry/issues/805)) ([61a8cf3](https://github.com/audiagentic/bigcherry/commit/61a8cf36d46e1afac2ea3c5f1026e7cbd98cdfba))
* **serving:** say why a start has no live placement policy (RHP18) ([#804](https://github.com/audiagentic/bigcherry/issues/804)) ([3a15d2c](https://github.com/audiagentic/bigcherry/commit/3a15d2c68f0ed27ef79ac8b4e80fd4398f6c7f14))
* **serving:** the measured-plan key covers the helpers' budgets (a plan measured for one tail is never found for another) ([#790](https://github.com/audiagentic/bigcherry/issues/790)) ([856b91e](https://github.com/audiagentic/bigcherry/commit/856b91eb713728fedd1a3b61d3bda72b1c0cd292))


### Performance

* **moe-remote:** tail quad kernel decodes W4 in registers and uses v_add_f32_dpp (TK01/TK02) ([#794](https://github.com/audiagentic/bigcherry/issues/794)) ([2602d69](https://github.com/audiagentic/bigcherry/commit/2602d6970ab917444c542ae4695e2f728006ec52))
* **moe-remote:** tail quad kernel widens E4M3 activations to fp16 two codes at a time (TK04) ([#797](https://github.com/audiagentic/bigcherry/issues/797)) ([9bd5d6f](https://github.com/audiagentic/bigcherry/commit/9bd5d6f2a086f8447a1ca45fb826ff957e65bbf2))

## [1170.14.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-1170.13.0...bc-radiance-1170.14.0) (2026-11-09)


### New and changed

* **moe-remote:** helper rows join the fused MoE gather + reducing hc write at decode-sized steps (RAD49) ([#777](https://github.com/audiagentic/bigcherry/issues/777)) ([2465b38](https://github.com/audiagentic/bigcherry/commit/2465b383ca35a0975d1de3fe02d4f35091fe1a3f))

## [1170.13.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-1170.12.0...bc-radiance-1170.13.0) (2026-11-08)


### New and changed

* **moe-remote:** full-width-once helper rows and N helpers behind a TP engine (protocol v25, flashnext-tp2xtx) ([#771](https://github.com/audiagentic/bigcherry/issues/771)) ([a139d29](https://github.com/audiagentic/bigcherry/commit/a139d293c620b4db93c544df6ee2b6ae4943979e))
* **radiance:** a tensor-parallel engine with its remote-MoE helper (flashnext-tp2xtx-r9700) ([#770](https://github.com/audiagentic/bigcherry/issues/770)) ([6f7de47](https://github.com/audiagentic/bigcherry/commit/6f7de471ae874d5339648aca02c9e53ebf732e5a))


### Fixes

* **build:** the build plan id covers the repository files components read outside their directories ([#763](https://github.com/audiagentic/bigcherry/issues/763)) ([aaa923b](https://github.com/audiagentic/bigcherry/commit/aaa923bceddf5619c67aabbb3d7be0d4e8903d6f))
* **launcher:** say at once when the helpers are up but the hand-off segment is missing; name the errno when the engine cannot open it ([#772](https://github.com/audiagentic/bigcherry/issues/772)) ([9cadcd2](https://github.com/audiagentic/bigcherry/commit/9cadcd2d50329d1640a9caf2b06c35f2d6d1218e))
* **moe-remote:** a helper unlinks the hand-off segment only if the name still names the one it created ([#773](https://github.com/audiagentic/bigcherry/issues/773)) ([9bbfa19](https://github.com/audiagentic/bigcherry/commit/9bbfa19a5e109226f487ff7f2a4c07effb40db48))

## [1170.12.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-1170.11.0...bc-radiance-1170.12.0) (2026-11-08)


### New and changed

* **launcher:** every layout starts from its measured manifest, and the launcher exports no setting ([#759](https://github.com/audiagentic/bigcherry/issues/759)) ([969b446](https://github.com/audiagentic/bigcherry/commit/969b446454f47663ca1aa3cabd4e79d0abdd3529))

## [1170.11.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-1170.10.0...bc-radiance-1170.11.0) (2026-11-08)


### New and changed

* **libr3:** shelved and diagnostic kernel switches no longer read the environment ([#729](https://github.com/audiagentic/bigcherry/issues/729)) ([efe82db](https://github.com/audiagentic/bigcherry/commit/efe82db34c31b11c8671c9dbdf5ce410045c74a8))
* **radiance:** n-gram and engine-side hand-off settings leave the environment (contract amendment 16) ([#736](https://github.com/audiagentic/bigcherry/issues/736)) ([b748873](https://github.com/audiagentic/bigcherry/commit/b74887322b042849627f12750cf2a66dc29de944))
* **radiance:** paced forced churn (spec.experiment.placement.forced.pace_requests, contract amendment 15) ([#733](https://github.com/audiagentic/bigcherry/issues/733)) ([30c7752](https://github.com/audiagentic/bigcherry/commit/30c775265cf2098d23ce16970ce13995d4eb83e8))
* **serving:** the patch and diagnostic-build switches are spec.experiment.engine fields (contract amendment 17) ([#738](https://github.com/audiagentic/bigcherry/issues/738)) ([d5d149b](https://github.com/audiagentic/bigcherry/commit/d5d149b4441ec27ee087b3ecd60663cade18e977))


### Fixes

* **build:** libr3/libr2 unit cuids do not depend on the build directory, so their compiles hit ccache; radiance build triggers match its inputs ([#740](https://github.com/audiagentic/bigcherry/issues/740)) ([b96f1c1](https://github.com/audiagentic/bigcherry/commit/b96f1c11c9ea11c648cd36720255c94c54268273))

## [1170.10.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-1170.9.0...bc-radiance-1170.10.0) (2026-11-07)


### New and changed

* **serving:** kernel switches are manifest fields the engine applies at start (contract amendment 14) ([#728](https://github.com/audiagentic/bigcherry/issues/728)) ([a77426d](https://github.com/audiagentic/bigcherry/commit/a77426dc1efd078a3db97c8bd990af61e8407301))

## [1170.9.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-1170.8.0...bc-radiance-1170.9.0) (2026-11-07)


### New and changed

* **patch:** promote rad0009_serving_manifest ([#716](https://github.com/audiagentic/bigcherry/issues/716)) ([07ce540](https://github.com/audiagentic/bigcherry/commit/07ce5401b5ed371b8b50e1b3207dfa1bd5c2e542))
* **patch:** promote rad0009_serving_manifest ([#725](https://github.com/audiagentic/bigcherry/issues/725)) ([159a1c9](https://github.com/audiagentic/bigcherry/commit/159a1c9bb20f4b8f56a30376fc2f129dc52c1e1d))
* **radiance:** KL runs start from a serving manifest (rad0009 requalification) ([#711](https://github.com/audiagentic/bigcherry/issues/711)) ([05ab5b1](https://github.com/audiagentic/bigcherry/commit/05ab5b17121a53cf18d6b9aa69a4ff43d2f334e8))
* **radiance:** the engine takes its hand-off and route-histogram settings from the manifest; KL-only arms start with drafting off ([#714](https://github.com/audiagentic/bigcherry/issues/714)) ([b58adac](https://github.com/audiagentic/bigcherry/commit/b58adaca526b103577c7a311daa1b4bd14d11de1))
* **radiance:** the engine takes skip_owned from the manifest (rad0009 demoted for requalification) ([#720](https://github.com/audiagentic/bigcherry/issues/720)) ([c92976d](https://github.com/audiagentic/bigcherry/commit/c92976ddc05ffba7f7561164545fdbdb9cb9d851))


### Fixes

* **radiance:** forced churn opens on the first completed lane request, not publish_sequence ([#724](https://github.com/audiagentic/bigcherry/issues/724)) ([41b55cc](https://github.com/audiagentic/bigcherry/commit/41b55ccd50174405597bb1dba583175ed7dbca5e))
* **radiance:** forced placement churn waits for the engine's first published request ([#718](https://github.com/audiagentic/bigcherry/issues/718)) ([23d0ef4](https://github.com/audiagentic/bigcherry/commit/23d0ef44c89aec0540b9883de5b74d41416db78c))
* **radiance:** live-policy margin is the sampling error over one drift half-life of heat, so the derived gate can open ([#708](https://github.com/audiagentic/bigcherry/issues/708)) ([c86cf66](https://github.com/audiagentic/bigcherry/commit/c86cf66b5a3e13309666ba8241caac4e5216ece8))

## [1170.8.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-1170.7.0...bc-radiance-1170.8.0) (2026-11-07)


### New and changed

* **patch:** promote rad0013_mtp_pass_replay ([#702](https://github.com/audiagentic/bigcherry/issues/702)) ([57b87c0](https://github.com/audiagentic/bigcherry/commit/57b87c093d677b96e8faa78c057320523421e1dd))

## [1170.7.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-1170.6.0...bc-radiance-1170.7.0) (2026-11-07)


### New and changed

* **serving:** manifest fields for 80 more engine options (contract amendment 13) ([#700](https://github.com/audiagentic/bigcherry/issues/700)) ([e097088](https://github.com/audiagentic/bigcherry/commit/e0970887e18d76830c92032f3916c11398b5e0f4))


### Fixes

* **radiance:** rad0013 restores MTP draft/verify pass replay lost in v1.17 (~2% decode step), with a start guard ([#699](https://github.com/audiagentic/bigcherry/issues/699)) ([0976fa8](https://github.com/audiagentic/bigcherry/commit/0976fa82d12bf9d8efd4cc1b91713b19036f4a31))

## [1170.6.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-1170.5.1...bc-radiance-1170.6.0) (2026-11-07)


### New and changed

* **radiance:** campaign arms start from a serving manifest ([#692](https://github.com/audiagentic/bigcherry/issues/692)) ([7eb8664](https://github.com/audiagentic/bigcherry/commit/7eb8664105ec62f940424b94dc97b40379aa968b))
* **radiance:** RHP16 step 5, the live placement policy derives every setting from calibration (off until a layout is calibrated) ([#693](https://github.com/audiagentic/bigcherry/issues/693)) ([52c48e1](https://github.com/audiagentic/bigcherry/commit/52c48e1da291c2c47478146b054157cebbaefbe6))


### Fixes

* **moe:** replay sweep sizes its memory from the captured work ([#696](https://github.com/audiagentic/bigcherry/issues/696)) ([16f0110](https://github.com/audiagentic/bigcherry/commit/16f0110c543838d03c828b23374a0e87a75019e7))
* **radiance:** bc-serve writes engine-only manifests for dense models ([#691](https://github.com/audiagentic/bigcherry/issues/691)) ([11e5078](https://github.com/audiagentic/bigcherry/commit/11e50786e6a8defb77c896b15ab9fe562959f4d5))
* **radiance:** component tests run their assertions ([#688](https://github.com/audiagentic/bigcherry/issues/688)) ([8faeb6a](https://github.com/audiagentic/bigcherry/commit/8faeb6ab95151d30cac1ff2bb42428800a2e10f5))
* **rhp16:** arm calibration deadlines only on measurable evidence ([#695](https://github.com/audiagentic/bigcherry/issues/695)) ([8f37034](https://github.com/audiagentic/bigcherry/commit/8f37034d634300ecf528db4b8c74937986f799a1))

## [1170.5.1](https://github.com/audiagentic/bigcherry/compare/bc-radiance-1170.5.0...bc-radiance-1170.5.1) (2026-11-06)


### Fixes

* **radiance:** calibration-ingest handles the optional handoff of amendment 12 ([#686](https://github.com/audiagentic/bigcherry/issues/686)) ([6833529](https://github.com/audiagentic/bigcherry/commit/68335292abc65b1366fab0391113c42742390c9c))

## [1170.5.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-1170.4.0...bc-radiance-1170.5.0) (2026-11-06)


### New and changed

* **radiance:** RHP16 step 4, helper calibration records and the lab --calibrate run ([#682](https://github.com/audiagentic/bigcherry/issues/682)) ([a43c2cd](https://github.com/audiagentic/bigcherry/commit/a43c2cda93312bc3a079342b5938ddae442af642))
* **serving:** engine-only layouts; resolver reads layouts.toml; contract amendment 12 (RSC11 A2) ([#683](https://github.com/audiagentic/bigcherry/issues/683)) ([f115420](https://github.com/audiagentic/bigcherry/commit/f115420b7669bbe4e861dbd629e3e43f0ea0d837))

## [1170.4.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-1170.3.0...bc-radiance-1170.4.0) (2026-11-06)


### New and changed

* **serving:** --set keys for tp_wire, no_prefix_cache and gpu headroom; manifest operator guide (RSC11 A1) ([#677](https://github.com/audiagentic/bigcherry/issues/677)) ([666a9fc](https://github.com/audiagentic/bigcherry/commit/666a9fc2d11861f470c71ed8babef4ad56eb143b))

## [1170.3.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-1170.2.0...bc-radiance-1170.3.0) (2026-11-05)


### New and changed

* **radiance:** RHP16 step 3, bc-serve derives the live placement policy from calibration records ([#666](https://github.com/audiagentic/bigcherry/issues/666)) ([7cf2592](https://github.com/audiagentic/bigcherry/commit/7cf259297b385e4fa9cdff9504799c1254fb46e5))

## [1170.2.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-1170.1.0...bc-radiance-1170.2.0) (2026-11-05)


### New and changed

* **build:** stable compile paths so ccache hits across build ids ([#661](https://github.com/audiagentic/bigcherry/issues/661)) ([54ecaa6](https://github.com/audiagentic/bigcherry/commit/54ecaa6b4c12e9a2647950c874d9c58f4b81bff5))

## [1170.1.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-1170.0.0...bc-radiance-1170.1.0) (2026-11-05)


### New and changed

* **patch:** promote rad0009_serving_manifest, rad0011_plan_memory ([#663](https://github.com/audiagentic/bigcherry/issues/663)) ([d610837](https://github.com/audiagentic/bigcherry/commit/d610837b304f1193d2f36c05051def91b5e2478d))

## [1170.0.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-1160.5.0...bc-radiance-1170.0.0) (2026-11-05)


### New and changed

* **serving:** bc-serve refuses to run against a ROCm SDK other than the one its build recorded (BRVP06 item 5) ([#652](https://github.com/audiagentic/bigcherry/issues/652)) ([8b8e2fe](https://github.com/audiagentic/bigcherry/commit/8b8e2fee789ae240e9de44abf6e6a7fb19995486))
* **serving:** the engine starts from its measured manifest and admits its plan; contract amendment 11 (RSC08 S3) ([#651](https://github.com/audiagentic/bigcherry/issues/651)) ([d64b655](https://github.com/audiagentic/bigcherry/commit/d64b655dc9913fcfa5b6e64b259bc3812d1ef12e))

## [1160.5.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-1160.4.0...bc-radiance-1160.5.0) (2026-11-05)


### New and changed

* **patch:** a profile-evidence record carries forward across pin bumps when only the pin differs; rad0008 gets its promotion record from the evidence on hand ([#642](https://github.com/audiagentic/bigcherry/issues/642)) ([f2c2e2c](https://github.com/audiagentic/bigcherry/commit/f2c2e2c53c5339298667c92ebc775ba099a35338))
* **radiance:** helpers read their whole configuration from the serving manifest (RSC06, contract amendment 10) ([#633](https://github.com/audiagentic/bigcherry/issues/633)) ([9d5d0b8](https://github.com/audiagentic/bigcherry/commit/9d5d0b8081a1a60c2c2337d65c5b7d0d871d6788))

## [1160.4.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-1160.3.0...bc-radiance-1160.4.0) (2026-11-05)


### New and changed

* **radiance:** rad0009 reads the v1 manifest through the shared reader; the interim manifest format and bc-serve's own plan measurement are deleted (RSC08 S2b) ([#588](https://github.com/audiagentic/bigcherry/issues/588)) ([ef0579f](https://github.com/audiagentic/bigcherry/commit/ef0579fd48429c6ae37200056d5cec7c3c9ab9cf))

## [1160.3.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-1160.2.0...bc-radiance-1160.3.0) (2026-11-05)


### New and changed

* **radiance:** RHP16 - offline replay of the live placement policy over a recorded heat series ([#620](https://github.com/audiagentic/bigcherry/issues/620)) ([6f45c66](https://github.com/audiagentic/bigcherry/commit/6f45c668ccf738bcc68049da703b9cfa29ce207a))

## [1160.2.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-1160.1.0...bc-radiance-1160.2.0) (2026-11-05)


### New and changed

* **build:** every build names a ROCm stack; SDK recorded, hashed, bound to CI image and launcher (BRVP06) ([#611](https://github.com/audiagentic/bigcherry/issues/611)) ([131c2b1](https://github.com/audiagentic/bigcherry/commit/131c2b1fe77e3cc15560e883cb6faa2ef9f8f875))
* **radiance:** live expert placement policy (RHP slices H, I, J): target map = the static placer's plan for the live heat ([#597](https://github.com/audiagentic/bigcherry/issues/597)) ([4d3c217](https://github.com/audiagentic/bigcherry/commit/4d3c2178ea78faf6070ed60b9abc20959d23d072))
* **radiance:** RHP16 step 2 - the live policy measures transaction time and bandwidth, update gaps, hot-set drift and sampling error (no setting derived yet) ([#619](https://github.com/audiagentic/bigcherry/issues/619)) ([8acb6d8](https://github.com/audiagentic/bigcherry/commit/8acb6d884848b4c09e7fb6774b2f58a34d0fcf40))


### Fixes

* **radiance:** RHP16 - measure hot-set drift on per-interval counts, not on the heat the half-life decays; record the first measured values ([#621](https://github.com/audiagentic/bigcherry/issues/621)) ([18579f7](https://github.com/audiagentic/bigcherry/commit/18579f7396fc1cf3bbbe1b873c14f0499c750971))


### Performance

* **radiance:** RAD48 - native gfx11 int8 prefill tile (27B INT8 prefill GEMM 3.1x) ([#601](https://github.com/audiagentic/bigcherry/issues/601)) ([424a6e4](https://github.com/audiagentic/bigcherry/commit/424a6e47eb8462f1b6742d4f2964b817f84842e7))

## [1160.1.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-1160.0.0...bc-radiance-1160.1.0) (2026-11-04)


### New and changed

* **build:** BU01 Radiance CI cache, release bundle and kernel recompiles ([#584](https://github.com/audiagentic/bigcherry/issues/584)) ([e92fd1a](https://github.com/audiagentic/bigcherry/commit/e92fd1a20b20af491e2252455a516190d1db3891))
* **radiance:** qwen27b-2xtx layout - Qwen3.8-27B MXFP4 tensor-parallel over two RDNA3 cards ([#573](https://github.com/audiagentic/bigcherry/issues/573)) ([509d991](https://github.com/audiagentic/bigcherry/commit/509d991b83c0f42ad0d6295beb22a9feefe5da99))
* **radiance:** RHP slice H part 1 - heat source interface and policy-input builder (card-free, not wired) ([#591](https://github.com/audiagentic/bigcherry/issues/591)) ([40829e0](https://github.com/audiagentic/bigcherry/commit/40829e0dfff5ee5bbf8e03c52e528956f5fb9aee))
* **radiance:** RHP01 part 1 - rad0010 routing-evidence diagnostic patch ([#582](https://github.com/audiagentic/bigcherry/issues/582)) ([f48cc55](https://github.com/audiagentic/bigcherry/commit/f48cc5560e612faa81163627019223a557e19169))
* **radiance:** RHP11 slice D - live owner-map generations on the engine GPU, full epoch cycle ([#557](https://github.com/audiagentic/bigcherry/issues/557)) ([78704e2](https://github.com/audiagentic/bigcherry/commit/78704e2fa32676b2ac38821cc7e031b804ea396c))
* **radiance:** RHP11 slice E - live helper slot migration ([#558](https://github.com/audiagentic/bigcherry/issues/558)) ([c78a819](https://github.com/audiagentic/bigcherry/commit/c78a8191d57004b6cd67d5645a74f0f2f5b158c4))
* **radiance:** RHP11 slices F and G - combine epoch checks, v23 segment requirement, forced-move harness ([#572](https://github.com/audiagentic/bigcherry/issues/572)) ([aa38683](https://github.com/audiagentic/bigcherry/commit/aa38683d3dc457310dd88e4d15d91bfa8eddc94f))
* **serving:** bc-serve --write-manifest writes a v1 serving manifest from the resolver (RSC08 S2a) ([#578](https://github.com/audiagentic/bigcherry/issues/578)) ([a8e9554](https://github.com/audiagentic/bigcherry/commit/a8e9554d8f46948ba3a1574925cb060e66e25fcc))


### Fixes

* **radiance:** qwen27b-2xtx runs with 3 speculative draft tokens (single-stream decode 48 -&gt; 96.7 tok/s) ([#590](https://github.com/audiagentic/bigcherry/issues/590)) ([5c88f5c](https://github.com/audiagentic/bigcherry/commit/5c88f5c38ca8cdf27836c81c25ba17924b7264b6))
* **radiance:** r3_moe_worker replay runs the production bootstrap again ([#565](https://github.com/audiagentic/bigcherry/issues/565)) ([6eb31a7](https://github.com/audiagentic/bigcherry/commit/6eb31a708b92cefae2f90afed727e0638a449a50))
* **radiance:** RAD46 accurate gfx1030 rows kernels, selected per stage by request rows ([#577](https://github.com/audiagentic/bigcherry/issues/577)) ([5bcb0b0](https://github.com/audiagentic/bigcherry/commit/5bcb0b006cd0866500f733ba7691a3a810d52133))


### Performance

* **radiance:** RAD47 - gfx1100 MXFP4 GEMM rows: tiled from 17 rows up (27B 4 streams +27%, 6 streams +37%) ([#596](https://github.com/audiagentic/bigcherry/issues/596)) ([6195907](https://github.com/audiagentic/bigcherry/commit/6195907289734ba42f78a18e3962827b174e67ad))

## [1160.0.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-1140.0.0...bc-radiance-1160.0.0) (2026-11-03)


### New and changed

* **radiance:** pin radiance v1.16.0 (server hardening, the place caching layer, the RDNA3 libr3d plugin); plugins export the 1.16 ABI layout fingerprint ([#555](https://github.com/audiagentic/bigcherry/issues/555)). Release record, hardware evidence and known open items: docs/releases/notes/bc-radiance-1160.0.0.md

## [1140.0.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-180.0.0...bc-radiance-1140.0.0) (2026-11-03)


### New and changed

* **radiance:** pin radiance v1.14.0; production patch sets serving-core [rad0008, rad0002 promoted in #546], host-compat, serving-manifest. Release record, hardware evidence and known open items: docs/releases/notes/bc-radiance-1140.0.0.md

## [180.1.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-180.0.0...bc-radiance-180.1.0) (2026-10-21)


### New and changed

* **libr3:** checked runtime shared-memory layout_for(shape) beside the constexpr layout (RCS09-02) ([#321](https://github.com/audiagentic/bigcherry/issues/321)) ([bd1dd96](https://github.com/audiagentic/bigcherry/commit/bd1dd9669391760a2931268c6759599cebdb7e3d))
* **libr3:** expert width and every remaining expert-count site are runtime (RCS09-05b, 07) ([#328](https://github.com/audiagentic/bigcherry/issues/328)) ([f792f51](https://github.com/audiagentic/bigcherry/commit/f792f51e183abc63242effa3e07ac870780ee301))
* **libr3:** expert-backend contract with FP8 and W4 sizing and a capability probe (RCS05, RAD11) ([#317](https://github.com/audiagentic/bigcherry/issues/317)) ([5dc8fdc](https://github.com/audiagentic/bigcherry/commit/5dc8fdc370d47d21c93f0b42dc01c161a5b44450))
* **libr3:** FP8 decode GEMV for the small lane (RAD14) ([#331](https://github.com/audiagentic/bigcherry/issues/331)) ([09e3be7](https://github.com/audiagentic/bigcherry/commit/09e3be7deacf8c300b392f7da96263a0bbabb4ac))
* **libr3:** helper describes the container and refuses an unsupported format by name (RCS09, RAD11) ([#319](https://github.com/audiagentic/bigcherry/issues/319)) ([9ac5150](https://github.com/audiagentic/bigcherry/commit/9ac51507f7adab34e1e89d297e6ba4848fd60e28))
* **libr3:** helper small-lane classes, protocol v13, lane A/B harness (RAD12) ([#314](https://github.com/audiagentic/bigcherry/issues/314)) ([7bdd08a](https://github.com/audiagentic/bigcherry/commit/7bdd08ae5abb5006ad34aa2060d91869c21d6cbc))
* **libr3:** lane kernels and host references take hidden width, top-k and activation group from the model (RCS09-06) ([#327](https://github.com/audiagentic/bigcherry/issues/327)) ([fa17269](https://github.com/audiagentic/bigcherry/commit/fa17269a63c8768a04744390b6315e4e641da383))
* **libr3:** routing kernels take the expert count at runtime (RCS09-05a) ([#326](https://github.com/audiagentic/bigcherry/issues/326)) ([e912e49](https://github.com/audiagentic/bigcherry/commit/e912e49a8fd42612c6bfbef14fa1177402b8edac))
* **libr3:** shared-memory protocol v14 records the model shape (RCS09-03) ([#323](https://github.com/audiagentic/bigcherry/issues/323)) ([52b1c0d](https://github.com/audiagentic/bigcherry/commit/52b1c0dc286d9a929f5474fee63d306574fb699f))
* **libr3:** the worker serves FP8 block-scaled experts through radiance's fp8a8 grouped GEMM (RAD13) ([#330](https://github.com/audiagentic/bigcherry/issues/330)) ([73794d0](https://github.com/audiagentic/bigcherry/commit/73794d05bd18b287a08b9a2fca25a0f321d17b6d))
* **radiance:** bc-gfx12 hc_read prefill row stage 1 (RAD15) ([#358](https://github.com/audiagentic/bigcherry/issues/358)) ([48e2315](https://github.com/audiagentic/bigcherry/commit/48e2315bc0a95813c4651ac44fbeba4a36ec6f00))
* **radiance:** bc-gfx12 plugin - moe_gemm_q fp8a8 decode GEMV ahead of libr4d (RAD15) ([#355](https://github.com/audiagentic/bigcherry/issues/355)) ([92f76d9](https://github.com/audiagentic/bigcherry/commit/92f76d97eeb154e157cfd223d71f86e55bfcee4b))
* **radiance:** helper trace wall clock, per-round trace report and the RAD10-02 findings ([#307](https://github.com/audiagentic/bigcherry/issues/307)) ([996ca9c](https://github.com/audiagentic/bigcherry/commit/996ca9cf2f204b6215c6ca9502ce3c2b97be29f7))
* **radiance:** MTP prefix-cache bisection tooling, rad0006 and 35B model page (RAD14) ([#332](https://github.com/audiagentic/bigcherry/issues/332)) ([9f08db6](https://github.com/audiagentic/bigcherry/commit/9f08db69ab48ff427814f7c28ce1aa10d103aeca))
* **radiance:** packed-f16 two-row FP8 decode GEMV is the FP8 default (RAD14) ([#338](https://github.com/audiagentic/bigcherry/issues/338)) ([f28517c](https://github.com/audiagentic/bigcherry/commit/f28517cdcbd1f25e2785a70bb6a6ee2d34ff4c87))
* **radiance:** replay_hash cross-build bit-identity check for the worker (RCS05) ([#335](https://github.com/audiagentic/bigcherry/issues/335)) ([234c762](https://github.com/audiagentic/bigcherry/commit/234c7623f1c1cb6b976ce6588bdc509217f68b53))
* **radiance:** W4 packed-f16 decode GEMV, parked as evaluated (RAD14) ([#345](https://github.com/audiagentic/bigcherry/issues/345)) ([09b6850](https://github.com/audiagentic/bigcherry/commit/09b6850c4dddfd23e7e34e9f7b249ea9d70b5795))
* **radiance:** wide FP8 decode GEMV (default for FP8), few-rows FP8 kernel, multi-row GEMV (evaluated), kernel-time replay tooling (RAD14) ([#337](https://github.com/audiagentic/bigcherry/issues/337)) ([a12b39a](https://github.com/audiagentic/bigcherry/commit/a12b39ab7f153e9b66c51d5dfa6dfd31621b2760))


### Fixes

* **radiance:** core tests after the 1.8.0 bump and a CI job that runs them ([#305](https://github.com/audiagentic/bigcherry/issues/305)) ([df3cfe7](https://github.com/audiagentic/bigcherry/commit/df3cfe743f60ebab3b8ea03647d63ac4c6ddb128))

## [180.0.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-170.0.0...bc-radiance-180.0.0) (2026-10-18)


### New and changed

* **campaign:** engine acceptance against stored baselines; stored KLD references (MEN17) ([#269](https://github.com/audiagentic/bigcherry/issues/269)) ([8e3e5ab](https://github.com/audiagentic/bigcherry/commit/8e3e5abbe2710c2d3a1c6bcc1b14b2c4e0f412c0))
* **radiance:** 16-byte accesses for the helper's activation copy and result write (R3_MOE_HELPER_VECIO, default on) (RAD06) ([#278](https://github.com/audiagentic/bigcherry/issues/278)) ([c06dd0a](https://github.com/audiagentic/bigcherry/commit/c06dd0a9b1c26ba40866158c663ae1c116947810))
* **radiance:** bump to radiance 1.8.0 (MEN12) ([#289](https://github.com/audiagentic/bigcherry/issues/289)) ([b3eabe1](https://github.com/audiagentic/bigcherry/commit/b3eabe1f2bad747e6094ba1323fc836520eb8327))
* **radiance:** f16 WMMA MoE GEMM in the helpers (R3_MOE_FP16, default on) + replay sweep harness (RAD06) ([#276](https://github.com/audiagentic/bigcherry/issues/276)) ([5fea8be](https://github.com/audiagentic/bigcherry/commit/5fea8be8b0a5e8ebef13a3fa0a06083ad8bc0440))
* **radiance:** few-rows kernel on the decode lane (R3_MOE_HELPER_ROWS_SMALL, default off, evaluated) (RAD06) ([#283](https://github.com/audiagentic/bigcherry/issues/283)) ([52457e2](https://github.com/audiagentic/bigcherry/commit/52457e2ea12a23aa3bd1bc775ece5a4ca919b19a))
* **radiance:** fold the small lane's activation copy and table selection into the fused routing kernel (RAD06) ([#284](https://github.com/audiagentic/bigcherry/issues/284)) ([7d1d56a](https://github.com/audiagentic/bigcherry/commit/7d1d56a545b696500ca48829fd180c99f400d715))
* **radiance:** fused small-lane routing (decode +5-8%), unprofiled critical-path trace, protocol version 12 (RAD06/RHP) ([#282](https://github.com/audiagentic/bigcherry/issues/282)) ([6b485c4](https://github.com/audiagentic/bigcherry/commit/6b485c4c8f809abcfd0fa6868211d8c8187d0af6))
* **radiance:** helper request capture/replay + GEMV_LARGE_ROWS (default off) (RAD06) ([#274](https://github.com/audiagentic/bigcherry/issues/274)) ([cec1316](https://github.com/audiagentic/bigcherry/commit/cec1316175b920fe8b4dc37cc136dc7cab17232e))
* **radiance:** long-run tile split (R3_MOE_HELPER_MOE_LONG_ROWS, default off, evaluated) + counter/lab scripts (RAD06) ([#275](https://github.com/audiagentic/bigcherry/issues/275)) ([abaa59f](https://github.com/audiagentic/bigcherry/commit/abaa59fe9d2fea4d875058830ed1c6567f044876))
* **radiance:** per-layer cost-balanced helper ownership (R3_MOE_HELPER_BALANCE, default off, evaluated) (RAD06/RHP) ([#280](https://github.com/audiagentic/bigcherry/issues/280)) ([7e7caa0](https://github.com/audiagentic/bigcherry/commit/7e7caa0278f0ccef3b0517be59fcfa5ce0e2f0a5))
* **radiance:** R3_MOE_AHALF (default on), real-activation helper capture, replay sweep checksum (RAD06) ([#277](https://github.com/audiagentic/bigcherry/issues/277)) ([9fdbe49](https://github.com/audiagentic/bigcherry/commit/9fdbe495a0a14d0ad3f47da55d4c2767cff6125c))
* **radiance:** the engine's decode-sized activation staging joins the publish kernel (R3_MOE_HELPER_FUSESTAGE, default on) (RAD06) ([#285](https://github.com/audiagentic/bigcherry/issues/285)) ([2c7c170](https://github.com/audiagentic/bigcherry/commit/2c7c17080cea3ae16ec1ecaa8cb6c9a8c9e05dc9))
* **radiance:** validate the five libr3 helper settings with run evidence (RAD06) ([#288](https://github.com/audiagentic/bigcherry/issues/288)) ([8af8e58](https://github.com/audiagentic/bigcherry/commit/8af8e5826913b236d5abe96c8e9ca60894d4b0ff))
* **release:** native rewrite drift phase; pin-release confirm-then-run and release PR checks (MEN19) ([#271](https://github.com/audiagentic/bigcherry/issues/271)) ([20c2725](https://github.com/audiagentic/bigcherry/commit/20c27259c041372598adc72c7a65a01707e590f3))


### Fixes

* **radiance:** the lab source takes the host-compat patch set (MEN12) ([#291](https://github.com/audiagentic/bigcherry/issues/291)) ([66fb859](https://github.com/audiagentic/bigcherry/commit/66fb8596474c384406b20e2a36b3119c274befa4))


### Performance

* **radiance:** helper MoE GEMM tuning on gfx1100 - narrow down tile, request histogram, form/tile pins (RAD06) ([#273](https://github.com/audiagentic/bigcherry/issues/273)) ([31ee442](https://github.com/audiagentic/bigcherry/commit/31ee44280d53ff926c612586b5204f3cc7bb1335))

## [170.0.0](https://github.com/audiagentic/bigcherry/compare/bc-radiance-130.0.0...bc-radiance-170.0.0) (2026-10-17)


### New and changed

* **build:** engine-aware build context, GPU-target option and default binary (RAD01 PR 4) ([#220](https://github.com/audiagentic/bigcherry/issues/220)) ([7a88895](https://github.com/audiagentic/bigcherry/commit/7a88895c504fac8d5bebfa1f65d2b2761b4fa46e))
* **build:** lanes build the engine's runtime and components; build identity binds them (RAD01 PR 8b) ([#225](https://github.com/audiagentic/bigcherry/issues/225)) ([cfdd9cb](https://github.com/audiagentic/bigcherry/commit/cfdd9cb95d41658708ac4b0d3b637d1c56a26114))
* **campaign:** engine adapters and sidecar processes for server A/B; radiance helper layout (MEN11) ([#247](https://github.com/audiagentic/bigcherry/issues/247)) ([9b99b35](https://github.com/audiagentic/bigcherry/commit/9b99b35293dedf442bcae1f97210f3a40e73e51e))
* **campaign:** RAM-only CPU smoke test per engine, first phase of pin-bump (MEN15) ([#258](https://github.com/audiagentic/bigcherry/issues/258)) ([f8b514b](https://github.com/audiagentic/bigcherry/commit/f8b514b0fd1311748faf18e670f4d905bfec2c77))
* **config:** each engine declares its recipes; Radiance recipes (RAD01 PR 3) ([#219](https://github.com/audiagentic/bigcherry/issues/219)) ([e8ee8e5](https://github.com/audiagentic/bigcherry/commit/e8ee8e5f2c8e5fe739f87b792b1bd2dee9f2fb6f))
* engine registry for per-engine patch, overlay and vendor locations ([#87](https://github.com/audiagentic/bigcherry/issues/87)) ([c9a8c58](https://github.com/audiagentic/bigcherry/commit/c9a8c58eab5e86b5e6122e5d62c17a799949b8e4))
* engine serve specification and engine-neutral server runner (MEN03) ([#90](https://github.com/audiagentic/bigcherry/issues/90)) ([b72b150](https://github.com/audiagentic/bigcherry/commit/b72b1504e06656e86c89ca3dc730a0cad136d230))
* **experiment:** engine-neutral activation and KL quality evidence; radiance adapter (RAD01 PR 7) ([#223](https://github.com/audiagentic/bigcherry/issues/223)) ([5d7f649](https://github.com/audiagentic/bigcherry/commit/5d7f649d9217e815e9ea3d289d410ba5c173b615))
* **experiment:** KLD reports median, P99, P99.9 and top-1 agreement (RAD08) ([#249](https://github.com/audiagentic/bigcherry/issues/249)) ([9c6d9fe](https://github.com/audiagentic/bigcherry/commit/9c6d9fed0e775e1910bc9240ea0fa1acb7c354b7))
* **patch:** engine-declared patch ID prefix; radiance patches become rad0001-rad0003 ([#232](https://github.com/audiagentic/bigcherry/issues/232)) ([3527b6a](https://github.com/audiagentic/bigcherry/commit/3527b6afae7e9e60e6f0168a81e6d2eac50590c4))
* **radiance:** dev build platform - radiance lanes build through bigcherry build (RAD01 PR 8a) ([#224](https://github.com/audiagentic/bigcherry/issues/224)) ([0df06a3](https://github.com/audiagentic/bigcherry/commit/0df06a3c61f56b605951a255b3e1a9d4b467d7a7))
* **radiance:** engine patches 0001-0003 as patch packages (RAD01 PR 1) ([#210](https://github.com/audiagentic/bigcherry/issues/210)) ([dd1fbdf](https://github.com/audiagentic/bigcherry/commit/dd1fbdf290a2b0448f1cb481a38874cf416c9bc1))
* **radiance:** libr3 as a declared engine component with typed runtime settings (RAD01 PR 5) ([#221](https://github.com/audiagentic/bigcherry/issues/221)) ([678dc96](https://github.com/audiagentic/bigcherry/commit/678dc96d8088754255fceac8ea3362bee54c953e))
* **radiance:** port to radiance 1.7.0 - thin-hook rad0002, diagnostics in rad0004, plugins on ABI 17, natives ported (MEN12) ([#261](https://github.com/audiagentic/bigcherry/issues/261)) ([2d374d1](https://github.com/audiagentic/bigcherry/commit/2d374d183770cee668a240e2138a3b3cda886571))
* **radiance:** R3_MOE_HELPER_ROWS declares an activation marker; harness A/B recorded (MEN11) ([#250](https://github.com/audiagentic/bigcherry/issues/250)) ([a6abb30](https://github.com/audiagentic/bigcherry/commit/a6abb30290b6b4b6a6485cb2de238ca7610cde88))
* **radiance:** R9700 engine with two XTX expert helpers - GPU mailbox protocol, placement, decode GEMV (RAD02-RAD06, RAD09) ([#236](https://github.com/audiagentic/bigcherry/issues/236)) ([63cc952](https://github.com/audiagentic/bigcherry/commit/63cc952f5df67093a70e038c67a9d6185aac20bb))
* **radiance:** R9700 expert helper - shared-memory protocol and helper skeleton (slice 2a) ([#230](https://github.com/audiagentic/bigcherry/issues/230)) ([ba708fb](https://github.com/audiagentic/bigcherry/commit/ba708fb43e4f1295050b4ac3fddf453d056138c4))
* **release:** per-engine bump and audit gates; radiance component gate (MEN10 step f) ([#260](https://github.com/audiagentic/bigcherry/issues/260)) ([3cef62f](https://github.com/audiagentic/bigcherry/commit/3cef62f94079c9686049d942c1f064a0d063e8f6))
* **release:** radiance release line with upstream-as-major versions (MEN13) ([#252](https://github.com/audiagentic/bigcherry/issues/252)) ([1bd9b91](https://github.com/audiagentic/bigcherry/commit/1bd9b914f386ecff3100480b6ca067b689d1a87b))


### Fixes

* **release:** tag pins in pin-release, one release-record key, pull fetches tags ([#264](https://github.com/audiagentic/bigcherry/issues/264)) ([6dc1788](https://github.com/audiagentic/bigcherry/commit/6dc17887235ae9674c7e05fa39fb81b9230c2c4c))

## Changelog
