# # src/app.py
# from fastapi import FastAPI, UploadFile, File, HTTPException
# from fastapi.responses import JSONResponse
# from src.pipeline import BankingPipeline
# from src.utils import config, logger
# import tempfile
# import os
# import time
# from src.speech_recognizer import SpeechRecognizer
# import logging
# from pydantic import BaseModel

# app = FastAPI()

# class TextRequest(BaseModel):
#     text: str

# # Initialize pipeline with speech recognition config
# logger.info("Initializing BankingPipeline with configuration...")
# speech_config = {
#     'model_path': config.get('speech', {}).get('model_path'),
#     'scorer_path': config.get('speech', {}).get('scorer_path')
# }
# logger.debug(f"Speech config: {speech_config}")

# pipeline = BankingPipeline(
#     max_workers=config.get('pipeline', {}).get('max_workers', 2),
#     speech_config=speech_config
# )
# logger.info("BankingPipeline initialized successfully")

# # @app.post("/predict_text")
# # async def predict_text(request: TextRequest):
# #     return await pipeline.process(request.text)


# @app.post("/predict_audio")
# async def predict_audio(audio: UploadFile = File(...)):
#     """Endpoint for audio processing using Whisper"""
#     logger.info(f"Received audio prediction request - {audio.filename} ({audio.content_type})")
#     start_time = time.time()
#     temp_path = None
    
#     try:
#         # Validate audio file
#         if not audio.content_type.startswith('audio/'):
#             logger.warning(f"Invalid file type received: {audio.content_type}")
#             raise HTTPException(
#                 status_code=400, 
#                 detail="Invalid file type. Please upload an audio file"
#             )

#         # Save the uploaded file temporarily
#         with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as temp_audio:
#             temp_path = temp_audio.name
#             file_size = await audio.read()
#             temp_audio.write(file_size)
#             logger.debug(f"Saved temporary audio file: {temp_path} ({len(file_size)} bytes)")

#         try:
#             # Initialize Whisper recognizer (could be moved to app startup)
#             recognizer = SpeechRecognizer(model_size="base")  # or "small"/"medium" for better accuracy
            
#             # Process through Whisper
#             logger.info("Starting audio transcription...")
#             transcription_start = time.time()
#             transcription_result = recognizer.transcribe_audio(temp_path)
#             transcription_time = time.time() - transcription_start
            
#             if not transcription_result["success"]:
#                 raise HTTPException(
#                     status_code=400,
#                     detail=f"Transcription failed: {transcription_result.get('error', 'Unknown error')}"
#                 )
            
#             logger.info(
#                 f"Transcription completed in {transcription_time:.2f}s | "
#                 f"Detected language: {transcription_result['language']} | "
#                 f"Text length: {len(transcription_result['text'])} chars"
#             )
            
#             # Process text through your existing pipeline
#             pipeline_start = time.time()
#             result = pipeline.process({"text": transcription_result["text"]})
#             pipeline_time = time.time() - pipeline_start
            
#             # Combine results
#             response = {
#                 **result,
#                 "transcription": {
#                     "text": transcription_result["text"],
#                     "language": transcription_result["language"],
#                     "processing_time": transcription_result["processing_time"]
#                 },
#                 "metadata": {
#                     "audio_file": audio.filename,
#                     "audio_type": audio.content_type,
#                     "total_processing_time": time.time() - start_time
#                 }
#             }
            
#             logger.info(
#                 f"Full processing completed in {pipeline_time:.2f}s | "
#                 f"Intent: {response.get('intent', {}).get('label')} | "
#                 f"Fraud: {response.get('is_fraud')}"
#             )
            
#             return JSONResponse(content=response)
            
#         finally:
#             # Clean up temporary file
#             if temp_path and os.path.exists(temp_path):
#                 try:
#                     os.remove(temp_path)
#                     logger.debug(f"Removed temporary file: {temp_path}")
#                 except Exception as e:
#                     logger.warning(f"Failed to remove temporary file {temp_path}: {e}")
                
#     except HTTPException as he:
#         logger.error(f"HTTP Exception during audio processing: {he.detail}")
#         raise
#     except Exception as e:
#         logger.error(f"Audio processing failed: {str(e)}", exc_info=True)
#         raise HTTPException(status_code=500, detail=str(e))

# if __name__ == "__main__":
#     import uvicorn
#     logger.info(f"Starting API on {config['api']['host']}:{config['api']['port']}")
#     logger.debug(f"Full configuration: {config}")
#     uvicorn.run(
#         app, 
#         host=config["api"]["host"], 
#         port=config["api"]["port"],
#         log_level="info"
#     )




from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
import uvicorn
import tempfile
import os
import time
import logging
from typing import Optional

# Assuming these modules exist in your project structure
from src.pipeline import BankingPipeline
from src.speech_recognizer import SpeechRecognizer
from src.utils import config, logger

import utils.transport
import utils.session
# Initialize FastAPI app
app = FastAPI()

# Initialize pipeline
logger.info("Initializing BankingPipeline with configuration...")
speech_config = {
    'model_path': config.get('speech', {}).get('model_path'),
    'scorer_path': config.get('speech', {}).get('scorer_path')
}
logger.debug(f"Speech config: {speech_config}")

try:
    pipeline = BankingPipeline(
        max_workers=config.get('pipeline', {}).get('max_workers', 2),
        speech_config=speech_config
    )
    logger.info("BankingPipeline initialized successfully")
except Exception as e:
    logger.error(f"Failed to initialize BankingPipeline: {e}")
    raise


@app.post("/predict_audio")
async def predict_audio(audio: UploadFile = File(...)):
    """
    Endpoint for audio-based banking command prediction.
    
    Expected audio format: WAV
    Expected content-type: audio/wav
    """
    logger.info(f"Received audio prediction request - {audio.filename} ({audio.content_type})")
    
    # Step 1: Validate input
    if not audio:
        logger.warning("No audio file provided in the request.")
        raise HTTPException(status_code=400, detail="No audio file provided.")
    
    if not audio.content_type.startswith("audio/"):
        logger.warning(f"Invalid content type: {audio.content_type}")
        raise HTTPException(
            status_code=400,
            detail=f"Invalid content type: {audio.content_type}. Expected audio/*"
        )

    # Step 2: Save uploaded file temporarily
    temp_path: Optional[str] = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmpfile:
            contents = await audio.read()
            tmpfile.write(contents)
            temp_path = tmpfile.name
            logger.debug(f"Saved temporary audio file: {temp_path}, size: {len(contents)} bytes")

        # Step 3: Initialize speech recognizer
        logger.info("Initializing Whisper speech recognizer...")
        recognizer = SpeechRecognizer(model_size="base")  # Can be made configurable

        # Step 4: Transcribe audio
        logger.info("Starting transcription with Whisper...")
        transcription_result = recognizer.transcribe_audio(temp_path)

        if not transcription_result["success"]:
            logger.error(f"Transcription failed: {transcription_result.get('error', 'Unknown error')}")
            raise HTTPException(
                status_code=500,
                detail=f"Transcription failed: {transcription_result.get('error', 'Unknown error')}"
            )

        logger.info(
            f"Transcription completed in {transcription_result['processing_time']:.2f}s | "
            f"Text: '{transcription_result['text']}'"
        )

        # Step 5: Process through banking NLP pipeline
        logger.info("Processing transcription through banking pipeline...")
        pipeline_result = pipeline.process({"text": transcription_result["text"]})

        # Step 6: Build final response
        response = {
            "transcription": {
                "text": transcription_result["text"],
                "language": transcription_result.get("language", "unknown"),
                "processing_time_seconds": transcription_result["processing_time"]
            },
            "banking_response": pipeline_result,
            "metadata": {
                "filename": audio.filename,
                "content_type": audio.content_type,
                "total_processing_time_seconds": time.time() - transcription_result.get("start_time", time.time())
            }
        }

        return JSONResponse(content=response)

    except Exception as e:
        logger.error(f"Audio processing failed: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))

    finally:
        # Step 7: Cleanup temporary file
        if temp_path and os.path.exists(temp_path):
            try:
                os.remove(temp_path)
                logger.debug(f"Removed temporary file: {temp_path}")
            except Exception as e:
                logger.warning(f"Failed to remove temporary file {temp_path}: {e}")


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")
