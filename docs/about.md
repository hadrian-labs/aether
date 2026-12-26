# What is Aether

Aether is a local inference engine for large language models: it runs them on your own NVIDIA Blackwell GPUs, on Linux and Windows.
What does not fit on the card, the experts of a mixture-of-experts model, lives in ordinary memory. Aether serves the OpenAI and
Anthropic APIs and a page to chat with a model and see what it does. Each model is one `.aether` file; [models](models/index.md)
lists the ones Aether runs. To start, see [running](running.md) and [configuration](configuration/index.md).

## Who builds Aether, and where it comes from

Aether is built by Hadrian Labs on [Basalt](https://github.com/jesdga95/basalt), the engine Jesús Gulfo founded and builds with its
[contributors](https://github.com/jesdga95/basalt/graphs/contributors). Most of the code here is theirs. Basalt itself started from
[Strata](https://github.com/Niko1221/Strata)'s code. Aether 1.1 starts from Basalt v0.11.0 and adds changes of its own; the code
keeps Basalt's names, so that a new Basalt version can be taken over.

The figures and measurements in these pages are Basalt's, taken with the version each page names, unless a page says otherwise.
Numbers such as `#2085` are issues and pull requests of Basalt's repository.

Basalt's `.basalt` files open in Aether as they are.

## Licence

MIT, for Basalt and for Aether. [LICENSE](../LICENSE) carries both names, and [THIRD_PARTY_LICENSES](../THIRD_PARTY_LICENSES) the other
projects whose work is in here.
