# The expert prefetch idles while there is nothing to fetch

While every expert this card computes itself is on the card, the next-layer expert prefetch makes no prediction and puts nothing on its queue;
when one leaves the card it goes on where it was. Its queue parks a barrier at every routed layer, which slows a compute
queue that shares its pipe: on qwen4-r9700-iq4r a start was 53 % slower in its first prompts with nothing to fetch (RSC61). Replies do not change.
