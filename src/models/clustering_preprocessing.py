#packages
import os, sys
import zipfile
import pandas as pd
import numpy as np
import argparse
from fastparquet import write
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import MinMaxScaler
from sklearn.neighbors import KernelDensity
from tqdm import tqdm


class ClusteringPreprocess:
	"""
	Preprocessing FOB to create LOB.

	Args:
		job_id (int, optionnal): Slurm job ID.
	"""
	def __init__(self, job_id: int = 0, resampling_unit: str = 'min'):
		"""
		Initializes the FOBPreprocessor instance.
		
		Attributes:
			path (str): Path of the current script.
			root_path (str): Root path of the project.
			job_id (int): Slurm job ID.
			raw_path (str): Path of the repository with raw data of FOB /data/raw/FOB/.
			processed_path (str): Path of the repository with processed data of FOB /data/processed/FOB/.
			processed_path (str): Path of the repository with processed data of LOB /data/processed/FOB/LOB/.
			processed_path (str): Path of the repository with processed data of FO /data/processed/FOB/FO/.
			fobdm (Class): Class from the FOB database management.
			FOB (DataFrame): FOB DataFrame.
			LOB (DataFrame): LOB DataFrame.
			FO (DataFrame): FO DataFrame.
			filename_tmp (str): Name of the temporary parquet file with LOB dataframe.
			filename_zip (str): Name of the gzip file with the final parquet file with LOB/FO dataframe.
			file (str): Name of the FOB file in process.
			isin (str): Name of the ISIN in process.
			resampling_unit (str): Rule of resampling for the FOB.
			
		Args:
			job_id (int, optionnal): Slurm job ID, Default=0.
		"""
		self.path = os.path.dirname(os.path.abspath(__file__))
		self.root_path = self.path
		while os.path.basename(self.root_path) != 'PhD_article_2':
			self.root_path =  os.path.dirname(self.root_path)
		
	def LOB_preprocessing(self, data, asset_char):
		"""Weight KDE by level size instead of allocating one row per share."""
		radius = asset_char["range"]
		tick = asset_char["Tick_step"]
		frames = []
		for _, chunk in data.groupby("index", sort=False):
			price = chunk.price.to_numpy(float)
			buy = chunk.side.to_numpy() == "Buy"
			if not buy.any() or buy.all():
				continue
			keep = (price >= price[buy].max() - radius) & (price <= price[~buy].min() + radius)
			keep &= chunk.notna().all(axis=1).to_numpy()
			part = chunk.loc[keep].copy()
			price, buy = price[keep], buy[keep]
			size = part["size"].to_numpy(float)
			if not len(size) or size.sum() == 0:
				continue
			smoothed = np.zeros(len(part))
			for mask in (buy, ~buy):
				if not mask.any():
					continue
				points = price[mask, None]
				weights = size[mask].astype(np.int64)
				if (weights < 0).any() or not weights.any():
					raise ValueError("KDE requires positive total volume per side")
				kde = KernelDensity(bandwidth=1.5 * tick).fit(points, sample_weight=weights)
				smoothed[mask] = np.exp(kde.score_samples(points)) * size[mask]
			part["side"] = np.where(buy, 1, -1)
			part["liquidity_ref"] = size.sum()
			part["smoothed_size"] = MinMaxScaler().fit_transform(smoothed[:, None]).ravel()
			part["max_local"] = smoothed == pd.Series(smoothed).rolling(5, center=True).max().to_numpy()
			frames.append(part)
		if not frames:
			return data.iloc[:0].copy()
		frame = pd.concat(frames).sort_index(kind="stable")
		peaks = frame.loc[frame.max_local]
		return pd.concat([frame, peaks, peaks], ignore_index=True)
