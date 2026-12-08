import React from 'react';
import { formatQPUTime } from '../utils/formatQPUTime';
import { CHIP, CHIP_DEVICE, CHIPS, EMPTY, HIGHLIGHT, ITEM, ITEM_TITLE, PANEL, PANEL_TITLE, SMALL_BUTTON, SMALL_BUTTON_PRIMARY } from './classes';

/**
 * Format timestamp to user-friendly string
 * @param {string} timestamp - ISO string timestamp
 * @returns {string} Formatted date string
 */
const formatTimestamp = (timestamp) => {
	try {
		const date = new Date(timestamp);
		return new Intl.DateTimeFormat('en-GB', {
			day: '2-digit',
			month: 'short',
			hour: '2-digit',
			minute: '2-digit'
		}).format(date);
	} catch {
		return 'Unknown date';
	}
};

const HistoryPanel = ({ history, onAddToBasket, onClearHistory }) => {
	return (
		<section className={`${PANEL} max-h-[28rem] overflow-y-auto`}>
			<div className="mb-2 flex items-center justify-between gap-2">
				<h3 className={PANEL_TITLE}>Estimation History</h3>
				{history.length > 0 && (
					<button
						type="button"
						className={SMALL_BUTTON}
						onClick={onClearHistory}
					>
						Clear History
					</button>
				)}
			</div>

			{history.length === 0 ? (
				<p className={EMPTY}>No previous estimations</p>
			) : (
				history.map((item, index) => (
					<div key={item.id || index} className={ITEM}>
						<div className="flex items-center justify-between gap-2">
							<h4 className={ITEM_TITLE}>
								{item.deviceName || 'Unknown Device'}
							</h4>
							<span className="text-sm text-on-surface-muted">
								{formatTimestamp(item.timestamp)}
							</span>
						</div>

						<div className={CHIPS}>
							<span className={CHIP_DEVICE}>Device: {item.deviceName}</span>
							<span className={CHIP}>Circuits: {item.params.batches}</span>
							<span className={CHIP}>Shots: {item.params.shots}</span>
							<span className={CHIP}>Qubits: {item.params.qubits}</span>
						</div>

						<div className="mt-2 flex flex-wrap items-center justify-between gap-2">
							<div className={`${HIGHLIGHT} px-3 py-1.5 font-medium`}>
								<span className="mr-1.5 text-sm font-normal">Estimated:</span>
								{formatQPUTime(item.qpuSeconds).label}
							</div>

							<button
								type="button"
								className={SMALL_BUTTON_PRIMARY}
								onClick={() => onAddToBasket(item)}
							>
								Add to Basket
							</button>
						</div>
					</div>
				))
			)}
		</section>
	);
};

export default HistoryPanel;
