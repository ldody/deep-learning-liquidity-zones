#packages
import os, sys
import zipfile
import pandas as pd
import numpy as np
import argparse
from fastparquet import write
from sklearn.preprocessing import MinMaxScaler
from tqdm import tqdm
#from tanh_normalizer import TanhNormaliser
from base_log import Base, log_execution


class RegressionPreprocess(Base):
	"""
	Preprocessing FOB to create LOB.

	Args:
		job_id (int, optionnal): Slurm job ID.
	"""
	def __init__(self, job_id: int = 0, var: float = 1.0, n_pred: int = 10):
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
			
		self.n_pred = n_pred
		self.var = var
		
	def preprocessing(self, df_data, df_ohlcv, new_var):
		'''
		Preprocessing LOB/FO data and OHLCV for CNN 2D model.
		'''
		self.var = new_var
		df_data = df_data.loc[df_data['rank_size'] <= 10, ['index', 'price_min', 'price_max', 'rank_size']]
		
		# Pad the whole panel in one allocation, retaining original order for price ties.
		counts = df_data.groupby("index").size()
		missing = self.n_pred - counts
		if (missing < 0).any():
			raise ValueError("More target intervals than prediction slots")
		padding = pd.DataFrame({"index": counts.index.repeat(missing),
								"price_min": 0, "price_max": 0, "rank_size": 0})
		df_data = pd.concat([df_data, padding], ignore_index=True).sort_values(["index", "price_min"])
		df_ohlcv['Volume'] = df_ohlcv['Volume'].fillna(0)
		df_ohlcv['Close'] = df_ohlcv['Close'].ffill()
		df_ohlcv = df_ohlcv.bfill(axis=1)
		
		ohlcv, data, n_interval, dates = self.prepare_sequences(df_ohlcv, df_data)
		
		scaled_ohlcv, scaled_data, ls_scaler_p, ls_scaler_v, scaler_r, scaler_nb = self.scaling(ohlcv, data)
		
		n_interval = scaler_nb.transform(n_interval.reshape(-1, 1))
				
		return scaled_data, scaled_ohlcv, n_interval, ls_scaler_p, ls_scaler_v, scaler_r, scaler_nb, dates
		

	def prepare_sequences(self, df_ohlcv, df_data, window_size: int=100):
		'''
		Preparing the sequences.
		'''
		# Convert once, then match window endpoints to the already padded labels.
		values = df_ohlcv.to_numpy()
		if len(values) < window_size:
			raise ValueError("Not enough OHLCV rows for one window")
		windows = np.lib.stride_tricks.sliding_window_view(values, window_size, axis=0).swapaxes(1, 2)
		groups = df_data.groupby("index", sort=False)
		counts = groups.size()
		if not counts.eq(self.n_pred).all():
			raise ValueError("Expected padded labels at each timestamp")
		times = pd.DatetimeIndex(windows[:, -1, 0])
		pos = counts.index.get_indexer(times)
		valid = pos >= 0
		if not valid.any():
			raise ValueError("No timestamps match between labels and OHLCV")
		targets = df_data.to_numpy().reshape(-1, self.n_pred, df_data.shape[1])
		indices = pos[valid]
		return (windows[valid], targets[indices], groups.rank_size.max().to_numpy(float)[indices],
				times[valid].tolist())

	def scaling(self, ohlcv, data):
		"""
		Scale all windows in bulk while retaining the per-window inverse transforms.
		"""
		x = ohlcv[:, :, 1:].astype(float)
		y = data[:, :, 1:].astype(float)
		anchor = x[:, -1, 0]
		prices = MinMaxScaler().fit(np.stack([anchor+self.var, anchor-self.var, anchor]))
		volumes = MinMaxScaler().fit(x[:, :, 4].T)
		rank = MinMaxScaler().fit([[1], [self.n_pred]])
		number = MinMaxScaler().fit([[0], [self.n_pred]])
		for block in (x[:, :, :4], y[:, :, :2]):
			block *= prices.scale_[:, None, None]
			block += prices.min_[:, None, None]
		x[:, :, 4] = volumes.transform(x[:, :, 4].T).T
		y[:, :, 2] = y[:, :, 2] * rank.scale_[0] + rank.min_[0]

		def split_scalers(batch):
			from copy import copy
			result = []
			for i in range(batch.n_features_in_):
				scaler = copy(batch)
				scaler.n_features_in_ = 1
				for field in ("scale_", "min_", "data_min_", "data_max_", "data_range_"):
					setattr(scaler, field, getattr(batch, field)[i:i+1])
				result.append(scaler)
			return result

		return (x.astype(np.float32), y.astype(np.float32), split_scalers(prices),
				split_scalers(volumes), rank, number)
