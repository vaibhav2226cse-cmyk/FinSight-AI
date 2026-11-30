from abc import ABC, abstractmethod
from typing import Optional
import pandas as pd

class BaseDataConnector(ABC):
    """Abstract base class for all data ingestion sources."""

    @abstractmethod
    def fetch_historical(
        self, 
        symbol: str, 
        start_date: Optional[str] = None, 
        end_date: Optional[str] = None
    ) -> pd.DataFrame:
        """
        Fetch historical price or economic series as a standardized DataFrame.
        DataFrame must contain:
        - trade_date / Date
        - open, high, low, close, volume (for market assets)
        - or value (for macro indicators)
        """
        pass
