# Security

Please report security problems privately with **Report a vulnerability** on the
repository's Security tab, not in a public issue. Only the latest version gets
fixes.

colabq handles your Google sign-in through the Colab CLI, a Hugging Face token if
you give it one, and the files in your project folder.
[How it works](docs/design.md#security) says what is sent and where it is kept.

The script you submit runs on the Colab machine with your folder, the variables
you name and your Hugging Face token. Only submit scripts you trust.
