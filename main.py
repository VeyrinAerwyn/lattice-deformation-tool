import os
import cv2
import aiohttp
import discord
import numpy as np
from PIL import Image
import imageio.v2 as imageio

from lattice_plotter import plot_lattice_points_by_image
from lattices_manipulation import lattice_deform_image, create_circular_lattice
from media_manipulation import circlize_image, extract_video_file

# CONSTANTS #
MIN_AREA = 250
DEBUG = False

def get_victim_picture(VictimMediaPath):
    with Image.open(VictimMediaPath) as img:
        isGIF = (img.format == "GIF")

        if isGIF:
            gifFrames = imageio.mimread(VictimMediaPath)
            return gifFrames

    return cv2.imread(VictimMediaPath)

def make_squishy_gif(VictimMediaPath): # Or Gif? 
    
    frames = []
    
    # I think i should make one that goes to the end and then goes back,, perfect loop!
    individualHandFrames = extract_video_file("cache/reference.mp4")
    victimMedia = get_victim_picture(VictimMediaPath)

    total = len(individualHandFrames) * 2 - 1

    for index in range(0, total, 1):

        filled = "=" * index
        empty = " " * (total - 1 - index)

        print(f"\rProgress: [{filled}{empty}] {index+1}/{total}")

        calculatedIndex = index - 2 * max(index - (len(individualHandFrames) - 1), 0)
    
        handImage = individualHandFrames[calculatedIndex]
        handImageH, handImageW = handImage.shape[:2]

        victimFrame = None
        if isinstance(victimMedia, list):
            victimFrame = cv2.cvtColor(victimMedia[calculatedIndex], cv2.COLOR_RGB2RGBA)
        elif isinstance(victimMedia, np.ndarray):
            victimFrame = cv2.cvtColor(victimMedia, cv2.COLOR_BGR2RGBA)
        else:
            raise FileNotFoundError("Invalid file format.")

        victimImage = cv2.resize(
            circlize_image(victimFrame),
            (handImageH, handImageW),
            interpolation=cv2.INTER_NEAREST
        )

        victimH, victimW = victimImage.shape[:2]
        radius = victimW / 2

        # Dont forget to ratio the hull so it fits the picture
        deformedLattice = (
            plot_lattice_points_by_image(handImage) / handImageH * victimH
        ).astype(np.int32)

        originalLattice = create_circular_lattice(
            (victimW / 2, victimH / 2),
            radius,
            len(deformedLattice)
        )

        deformedImage, modifiedCleanLattice = lattice_deform_image(
            victimImage,
            originalLattice,
            deformedLattice,
            radius,
            softness=100,
            steps=5
        )

        if DEBUG:
            cv2.polylines(deformedImage, [hull], isClosed=True, color=(0, 255, 0, 255), thickness=2)
            for (x, y) in modifiedCleanLattice:
                cv2.circle(deformedImage, (x, y), radius=3, color=(0, 0, 255, 255), thickness=0)

        _, squishyMask = cv2.threshold(
            cv2.cvtColor(handImage, cv2.COLOR_BGR2HSV)[:, :, 0],
            127,
            255,
            cv2.THRESH_BINARY
        )

        contours, _ = cv2.findContours(
            squishyMask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        cleanSquishyMask = np.zeros_like(squishyMask)

        # Just draws the BIG blobs and ignores the small tiny pixels that dont wanna be apart of the BLOB empire
        possibleContours = [cnt for cnt in contours if cv2.contourArea(cnt) >= MIN_AREA]
        cv2.drawContours(cleanSquishyMask, possibleContours, -1, 255, thickness=cv2.FILLED)

        # blur it out and redo the threshold
        cleanSquishyMask = cv2.GaussianBlur(cleanSquishyMask, (31, 31), 0)
        _, cleanSquishyMask = cv2.threshold(cleanSquishyMask, 127, 255, cv2.THRESH_BINARY)

        invertedSquishyMask = cv2.bitwise_not(cleanSquishyMask)

        handResult = cv2.bitwise_and(handImage, handImage, mask=invertedSquishyMask)
        squishyResult = cv2.bitwise_and(deformedImage, deformedImage, mask=cleanSquishyMask)

        if DEBUG:
            squishyResult = cv2.bitwise_and(squishyResult, squishyResult, mask=invertedSquishyMask)
            cv2.polylines(squishyResult, [hull], isClosed=True, color=(0, 255, 0, 255), thickness=2)

        finalSquishyImage = cv2.cvtColor(squishyResult, cv2.COLOR_RGB2RGBA)
        finalHandImage = cv2.cvtColor(handResult, cv2.COLOR_RGB2BGRA)

        pilHand = Image.fromarray(finalHandImage)
        pilSquishy = Image.fromarray(finalSquishyImage)

        pilFinal = pilHand.copy()
        pilFinal.paste(pilSquishy, [0,0], mask=pilSquishy)

        frames.append(pilFinal)

    frames[0].save(
        "cache/output.gif",
        save_all=True,
        append_images=frames[1:],
        duration=50, # 25
        loop=0,
        disposal=2,
    )

intents = discord.Intents.default()
client = discord.Client(intents=intents)
tree = discord.app_commands.CommandTree(client)

@tree.command(
    name="squish",
    description="turns a user into a stressball and squish them!",
)
@discord.app_commands.allowed_contexts(guilds=True, dms=True, private_channels=True)
@discord.app_commands.describe(user="Who to squish?")
@discord.app_commands.user_install
async def squish(interaction: discord.Interaction, user: discord.User):

    await interaction.response.defer(ephemeral=True, thinking=True)

    avatar_url = user.display_avatar.url  # Get avatar URL
    clean_url = avatar_url.split("?")[0]
    ext = os.path.splitext(clean_url)[1]
    filePath = f"cache/input{ext}"

    print("Avatar URL: ", avatar_url)
    print("writing to: ", filePath)

    async with aiohttp.ClientSession() as session:
        async with session.get(clean_url) as resp:
            if resp.status != 200:
                return await interaction.followup.send("Failed to download image.")
            data = await resp.read()

    with open(filePath, "wb") as f:
        f.write(data)

    make_squishy_gif(filePath)

    await interaction.followup.send(
        content="Bleh!!!!",
        file=discord.File("cache/output.gif")
    )

@client.event
async def on_ready():
    syncedCommands = await tree.sync()
    print("Synced: ", len(syncedCommands), " commands...")

client.run(os.environ['TOKEN'])