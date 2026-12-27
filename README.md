# ComfyUI-TrueOpen

ComfyUI nodes for the [TrueOpen](https://platform.trueopen.ai) API. Everything is rendered on TrueOpen's servers, so you do not need a GPU.

- **TrueOpen Image to Video** turns an image into a video.
- **TrueOpen Text to Image** draws an image from a prompt.

The nodes are free; each video and image is billed to your TrueOpen balance.

Needs ComfyUI v0.13.0 or newer; tested with v0.13.0, v0.47.5, v0.48.0 and v0.50.0. In older versions the seed of a new node changes after each run, so running it again bills a new result. The nodes use only libraries that ship with ComfyUI.

## Install

**With ComfyUI-Manager**

Open the Manager, search for `TrueOpen`, and install **TrueOpen**.

**With comfy-cli**

```bash
comfy node registry-install trueopen
```

The Manager and `comfy node update` cannot update a copy installed this way. To update it, run `comfy node registry-install trueopen --force-download`.

**With git**

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/TrueOpen/ComfyUI-TrueOpen.git
```

Restart ComfyUI after installing. The nodes are in the **TrueOpen** category.

## Set your API key

Create a key at <https://platform.trueopen.ai/keys>, then use one of these:

- **Environment variable.** Set `TRUEOPEN_API_KEY` before starting ComfyUI.

  ```bash
  export TRUEOPEN_API_KEY="your key"      # Linux, macOS
  ```

  ```bat
  setx TRUEOPEN_API_KEY "your key"
  ```

  On Windows, open a new terminal after `setx`, then start ComfyUI.

- **Config file.** Copy `config.example.json` to `config.json` in this folder and fill in `api_key`. Git ignores this file.

If both are set, the environment variable is used.

The nodes have no field for the key on purpose: ComfyUI saves every field into the workflow and into the files it creates. Never type the key into a prompt.

## Make a video

1. Open `example_workflows/image_to_video.json` (drag it into ComfyUI, or find it in **Templates** under **trueopen**, or under **ComfyUI-TrueOpen** if you installed with git).
2. Upload your picture in **Load Image**, which is marked in red until then, and write a prompt in **TrueOpen Image to Video**. To try the example as it is, upload `example_workflows/image_to_video.jpg` from this folder.
3. Click **Run**. A 5-second video usually takes about a minute, longer when there is a queue.

The video is saved to `ComfyUI/output/trueopen/` and shown on the node. You can also connect the `VIDEO` output to other nodes.

**Do not close ComfyUI while a video is being made.** TrueOpen keeps a finished video for about 3 minutes and allows one download. If ComfyUI is not running to fetch it, the video is lost but still billed.

| Input | Notes |
| --- | --- |
| `image` | One image, up to 2048 px on the long side. It is uploaded as PNG, or as JPEG if the PNG would be over 10 MB. |
| `prompt` | Required, up to 4000 characters. |
| `negative_prompt` | Optional, up to 2000 characters. |
| `resolution` | `480p` (832x480) or `720p` (1280x720). A portrait image gives a portrait video. The image is cropped from the center to fit. |
| `duration_seconds` | 1 to 5. |
| `seed` | Each new seed makes a new video. |

## Make an image

1. Open `example_workflows/text_to_image.json`.
2. Write a prompt. The model is Illustrious XL, made for anime and illustration; tags separated by commas work best.
3. Click **Run**. An image usually takes less than half a minute, longer when there is a queue.

The node gives its image to the next node. Connect **Save Image**, as the example does, to keep it.

| Input | Notes |
| --- | --- |
| `prompt` | Required, up to 4000 characters. |
| `negative_prompt` | Optional, up to 2000 characters. |
| `size` | Width x height. Every size has the same price. |
| `seed` | Each new seed makes a new image. |

## Price

You pay per second of video, at the 480p or 720p price, and per image. The prices are on <https://platform.trueopen.ai/pricing>. The ComfyUI log shows the estimated cost of each video and the price of each image.

- Failed videos and images are not billed.
- A cancelled video is not billed, unless it had already finished. Then it is billed, and the node saves it if it is still available.
- A cancelled image is not billed if TrueOpen notices the cancel before the image is finished. An image is often finished within a few seconds, so it may be billed even though you cancelled it. If its download had not started yet, it is lost, and running the workflow again makes and bills a new one.
- If you cancel while the finished image is being downloaded, it is always billed, but you can still save it. The ComfyUI log then tells you to run the workflow again right away, without changes. This does not work with `--cache-none`.
- A finished image that is lost because the connection breaks during its download is billed.
- Running the same workflow again right after it succeeded, without changes, reuses the result and costs nothing, also after you reload the page or open the saved workflow again. ComfyUI usually forgets the result when you run a different workflow in between, and always when you restart it or use `--cache-none`; the next run then makes and bills a new one. With `--force-output-rerun`, every run makes and bills a new video. To work on a finished video or image, load its file from the output folder.
- If the picture comes from a **Load Video** node, wait until that node shows its preview before you click **Run**. Otherwise a later run may make and bill the same video again.
- The seed stays fixed, so that running the same workflow again right after it succeeded does not bill twice. Change it to get another result. If you set `control_after_generate` to anything but `fixed`, every run makes and bills a new one.

See every charge at <https://platform.trueopen.ai/usage>.

## Errors

| Message or code | What to do |
| --- | --- |
| No TrueOpen API key found | Set the key as described above. Restart ComfyUI if you used the environment variable. |
| "This action is not allowed by the current security configuration", from ComfyUI-Manager during installation | The Manager blocks versions that the Comfy Registry has flagged when ComfyUI accepts connections from other computers (`--listen`). Add the line `trueopen` to `nodepack-whitelist.list`, next to the Manager's `config.ini`, and install again. |
| `invalid_api_key` | Check the key, or create a new one at <https://platform.trueopen.ai/keys>. |
| `insufficient_quota` | Top up at <https://platform.trueopen.ai/billing>. |
| `credit_limit_exceeded` | For accounts billed monthly: the credit left does not cover this request and the others still running. Email support to settle your balance. |
| `trial_credit_not_allowed` | Trial credit does not cover this model. Add paid balance at <https://platform.trueopen.ai/billing>. |
| `account_disabled` | Contact support. |
| `content_policy` | Change the prompt or image. The same request will be refused again. |
| `invalid_parameter` | Correct the input named in the message. |
| `model_not_found`, or the model is not available to your API key | Check that your key may use the video or image model, and that the model is online. If the model was renamed, update this node. |
| TrueOpen lists no image model for your API key | Check that your key may use the image model. If <https://llm.trueopen.ai/v1/models?modality=image> is empty in your browser too, image generation is not available at the moment. |
| `rate_limit_exceeded` | You have too many requests, videos or images running. The node waits and tries again for up to 10 minutes. |
| `capacity_exceeded` | TrueOpen is busy. The node waits and tries again for up to 10 minutes. If a queued video fails with this, run it again later. |
| `trial_video_limit_exceeded` | A limit of free trial accounts. The node waits and tries again for up to 10 minutes, or stops at once if the limit lasts longer, such as the daily one. Top up at <https://platform.trueopen.ai/billing> to lift the limit. |
| `service_unavailable`, `upstream_timeout`, `request_timeout`, `upstream_...`, `buffer_full`, `internal_error` | A problem at TrueOpen. Run it again in a few minutes. |
| TrueOpen did not confirm the request, or did not confirm that the video was stopped | The connection broke, or a proxy answered with HTTP 502 or 504. Check <https://platform.trueopen.ai/usage> before running again, so you do not pay twice. If an image was billed but did not arrive, email support. |
| The finished image did not arrive complete | The connection broke during the download. Email support with the request ID from the message. |
| TrueOpen no longer knows this video | The server restarted. Unfinished videos are refunded. Check <https://platform.trueopen.ai/usage>; if the video was billed, email support with the job ID. |
| `video_content_gone`, or the video was billed but could not be downloaded | Email support with the job ID from the message. |

Support: <support@trueopen.ai>

## Privacy

The nodes talk only to `https://llm.trueopen.ai`, do not follow redirects, do not update themselves, and send no usage data. They upload your image, prompts and settings to create the video or image.

## Development

```bash
pip install pytest requests aiohttp pillow
python -m pytest tests -c tests/pytest.ini  # needs the openssl command
```

## License

[MIT](LICENSE)
