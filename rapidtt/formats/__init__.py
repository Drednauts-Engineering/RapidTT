"""Conversation formats: how messages become token IDs, and how a reply is read back.

A format is a module here, and chat_format.py picks the one of the model. It says how the model was trained to read and write,
so its prompts are those of the official code to the last token (tests/formats_official.py compares them). It has

    NAMES       {a model in config/models: the name that clients see}
    DEFAULTS    sampling that the model card recommends, for what a request leaves open
    Tokenizer   the tokens of the model from the files of its release, and the prompts of conversations:
                Tokenizer(directory).render_chat(messages, ...) is a request.ChatPrompt, whose parser() reads the reply

request.py has what comes in, for all formats: messages, tools, images. tokens.py has IDs and their bytes. reply.py has what goes
out: the parser of a stream, stop strings, and arguments of tools as JSON.
"""
