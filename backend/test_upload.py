from fastapi import FastAPI, UploadFile, File
import asyncio

async def main():
    pass
    # We can just trust that UploadFile.read(size) takes a size argument.
    # It delegates to standard Starlette UploadFile which delegates to python file object.

