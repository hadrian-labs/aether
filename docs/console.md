# The console

The server's address, <http://127.0.0.1:8080/> unless you set another, opens Aether's console. `aether serve --open` opens it for you. It has
five pages: Console, Models, Chat, Requests and Hardware. Basalt's page is still there at `/classic` ([the classic page](classic-console.md)).

## Models

Start Aether without a model (`aether serve`, or `aether serve FOLDER`) and pick one here.

- **Folders:** paste a folder with `.aether` files and press Add Folder. Browse Folder opens a window to pick it, on the computer Aether runs on.
  The list is kept for the next start; the cross on a folder takes it off the list and deletes nothing.
- **What fits:** each model shows an estimate for the settings below it: the graphics memory it needs, the part for the conversation (KV) and
  the ordinary memory. "Would fit, but not right now" means that the card is large enough but part of its memory is in
  use, by a loaded model or by other programs; the line below says which.
- **Load Settings:** the cards, how several cards share the work, the precision of the KV cache, the longest conversation (Max Context), the
  drafter and its window, and pictures where the file can read them. A larger context leaves less room for the model.
- **Load Model** starts it. If another model is loaded, that one is unloaded first. On a loaded model the button reads Reload with these
  settings; Running now shows what it really runs with. Unload frees the graphics memory.
- **Copy CLI** copies the command that starts the same model with the same settings.

The Models page works in a browser on the computer Aether runs on; from another computer it needs an API key. Always set one when you open
Aether to your network (`--host 0.0.0.0 --api-key YOUR-KEY`): without it, anyone there can use the loaded model, unload it and read the
requests.

## Chat

A chat with the loaded model. Enter sends, Shift+Enter starts a new line.

- **Chats** are saved in this browser, not on the server: up to 300, fewer if they are long, because a browser gives a page about 5 MB; the
  oldest go first, and the page says so. Another browser does not see them, and clearing the browser's data deletes them. An answer goes on
  while you look at another chat, and a reload keeps what was written. Pictures are not saved: after a reload, attach them again.
- **Two tabs** can use the same chat. If both go on with it, each version is kept as a chat of its own.
- **Effort** sets how long the model thinks before it answers; off turns thinking off where the model allows it.
- **Attach** pictures, up to 6 of 10 MB each, for a model that reads them, and text or code files up to 256 KB each. Paste and drag work too.
- **Tune:** temperature, top-p, the longest answer and a system prompt. An empty field uses the model's own value.
- **Aether Docs** lets the model look up the running server's numbers and these pages, for questions about Aether itself. It only reads.
- **Export .md** saves the chat as a text file. An earlier message can be edited: sending it replaces everything after it.

## Console

The live numbers: writing speed, reading speed and how many drafted words were right, how full the conversation is, and where the model's
experts are: on the card, on a second card, or in ordinary memory. Experts in ordinary memory are normal for a model larger than the card, only
slower. Below are the recent requests and the engine's log.

## Requests

The requests the server has answered, from the console and from other programs: what was sent, the thinking, the answer and the timing. The server
keeps the last 100 of each model in memory until the model is loaded anew or Aether stops, long texts shortened; Clear empties the list. Anyone
who may open the console can read them, so set an API key before you let others in.

## Hardware

Each graphics card's memory, load, temperature, power and link, and the computer's memory.

## Connect and Bench & Share

- **Connect** has the address, the key and the model's name for Claude Code, Cursor, Cline, Python and curl, ready to copy.
- **Bench & Share** measures the loaded model on three short texts and one long prompt and makes a picture of the result. Nothing is sent
  anywhere: you copy or download the picture.

A server started with `--api-key` asks for the key first. The browser keeps it.
