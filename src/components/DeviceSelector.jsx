import React from 'react';
import vttQ50Image from '../assets/vtt-q50.jpg';
import aaltoQ20Image from '../assets/aalto-q20.jpg';
import { PANEL, PANEL_TITLE } from './classes';

const DeviceCard = ({ title, image, isSelected, onClick }) => {
	// Force event handler to be directly attached
	const handleCardClick = (e) => {
		e.preventDefault();
		e.stopPropagation();
		console.log(`Clicked on ${title}`);
		onClick();
	};

	return (
		<button
			type="button"
			className={`device-card relative flex h-full w-full cursor-pointer flex-col items-center overflow-hidden border bg-surface p-3 transition ${isSelected ? 'border-primary' : 'border-border opacity-50 hover:opacity-75'}`}
			onClick={handleCardClick}
			data-selected={isSelected ? 'true' : 'false'}
			aria-pressed={isSelected}
		>
			{isSelected && <span className="absolute inset-y-0 left-0 w-[5px] bg-primary" aria-hidden="true"></span>}
			<span className="mb-3 flex h-[9.8rem] w-full items-center justify-center p-1.5">
				<img
					src={image.src}
					alt={`${title} device`}
					className="max-h-full max-w-full object-contain"
				/>
			</span>
			<span className="font-medium">
				{title}
			</span>
		</button>
	);
};

const DeviceSelector = ({ selectedDevice, onDeviceSelect }) => {
	return (
		<section className={PANEL}>
			<h3 className={`${PANEL_TITLE} mb-4`}>
				Select Quantum Computer
			</h3>
			<div className="grid grid-cols-2 gap-4">
				<DeviceCard
					title="VTT Q50"
					image={vttQ50Image}
					isSelected={selectedDevice === 'vtt-q50'}
					onClick={() => onDeviceSelect('vtt-q50')}
				/>
				<DeviceCard
					title="Aalto Q20"
					image={aaltoQ20Image}
					isSelected={selectedDevice === 'aalto-q20'}
					onClick={() => onDeviceSelect('aalto-q20')}
				/>
			</div>
		</section>
	);
};

export default DeviceSelector;
