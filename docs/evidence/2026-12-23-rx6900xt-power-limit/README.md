# RX 6900 XT (gfx1030) helper limits in the `efficient` power profile

Owner direction, 2026-12-23: run the card lower by default, without prior testing.

- Why: the host reset hard several times that morning, and its log showed many correctable PCIe errors (BadDLLP) on
  this card's link before the first reset. The cause of the resets is not established.
- Setting: helper role, maximum shader clock 2000 MHz (card default 2569), board power cap 272 W (the card's minimum;
  default 303).
- Not measured: no speed, stability or power run stands behind these values. They are a precaution, not a tuning result.
- Scope: a profile rule applies to the cards of the model being started, and the model's stop restores what ran before.
